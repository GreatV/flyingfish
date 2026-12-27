use super::*;

impl ParakeetEncoder {
    /// Fifteen relative tables, L = 4, 8, ..., 60. `945 * 1024 * 4 = 3_870_720` bytes, uploaded once.
    pub fn stream(&self) -> Result<NemotronStream> {
        let conformer = &self.conformer;
        ensure!(
            conformer.chunk_size == 4
                && conformer.left_chunks == 14
                && conformer.pad_left == 2
                && conformer.pad_right == 1
                && conformer.depthwise_left == 8
                && conformer.hidden == 1024
                && conformer.heads == 8
                && conformer.layers == 24
                && conformer.conv_kernel == 9
                && !conformer.conv_batch_norm
                && !conformer.convolution_bias
                && self.blocks.len() == 24,
            "streaming session requires the published Nemotron encoder"
        );
        // Two cache generations, 56 key/value rows and eight convolution rows per layer.
        self.prepare_position_slots(
            &[60],
            2 * self.blocks.len() * (2 * 56 + 8) * 1024 * size_of::<f32>() + 3_870_720,
        )?;
        let mut tables = Vec::with_capacity(15);
        let mut bytes = 0usize;
        for step in 1..=15 {
            let values = self.positions(4 * step)?;
            bytes += values.len() * 4;
            tables.push(self.stream.clone_htod(&values)?);
        }
        ensure!(
            bytes == 3_870_720 && tables.len() == 15,
            "resident position tables are {bytes} bytes across {} lengths",
            tables.len()
        );
        let mut keys = Vec::with_capacity(24);
        let mut values = Vec::with_capacity(24);
        let mut depthwise = Vec::with_capacity(24);
        for _ in 0..24 {
            keys.push(self.stream.null()?);
            values.push(self.stream.null()?);
            depthwise.push(self.stream.alloc_zeros(8 * 1024)?);
        }
        #[cfg(test)]
        POSITION_UPLOADS.fetch_add(15, std::sync::atomic::Ordering::Relaxed);
        Ok(NemotronStream {
            tables,
            keys,
            values,
            depthwise,
            conv: [None, None, None],
            mask: self.stream.clone_htod(&vec![1u8; 60])?,
            key_frames: 0,
            cumulative: 0,
            chunks: 0,
        })
    }

    pub fn encode_chunk(&self, session: &mut NemotronStream, mel: &[f32]) -> Result<StreamChunk> {
        self.read_chunk(
            session,
            mel,
            #[cfg(test)]
            StreamOmit::None,
        )
    }

    #[cfg(test)]
    pub fn encode_chunk_omitting(
        &self,
        session: &mut NemotronStream,
        mel: &[f32],
        omit: StreamOmit,
    ) -> Result<StreamChunk> {
        self.read_chunk(session, mel, omit)
    }

    fn read_chunk(
        &self,
        session: &mut NemotronStream,
        mel: &[f32],
        #[cfg(test)] omit: StreamOmit,
    ) -> Result<StreamChunk> {
        let mut output = StreamChunk::default();
        let (hidden, caches) = self.run_chunk(
            session,
            mel,
            Some(&mut output),
            #[cfg(test)]
            omit,
        )?;
        output.encoder = self.stream.clone_dtoh(&hidden)?;
        #[cfg(test)]
        if omit != StreamOmit::None {
            return Ok(output);
        }
        self.commit_chunk(session, caches)?;
        Ok(output)
    }

    pub(in crate::backend::gpu) fn encode_chunk_device(
        &self,
        session: &mut NemotronStream,
        mel: &[f32],
    ) -> Result<CudaSlice<f32>> {
        let (hidden, caches) = self.run_chunk(
            session,
            mel,
            None,
            #[cfg(test)]
            StreamOmit::None,
        )?;
        self.commit_chunk(session, caches)?;
        Ok(hidden)
    }

    fn commit_chunk(&self, session: &mut NemotronStream, caches: ChunkCaches) -> Result<()> {
        let next_frames = (session.key_frames + 4).min(56);
        let width = self.conformer.hidden as usize;
        ensure!(
            caches.keys.len() == 24
                && caches.values.len() == 24
                && caches.depthwise.len() == 24
                && caches
                    .keys
                    .iter()
                    .zip(caches.values.iter())
                    .all(
                        |(key, value)| key.len() == next_frames * width && value.len() == key.len()
                    )
                && caches
                    .depthwise
                    .iter()
                    .all(|cache| cache.len() == 8 * width)
                && caches.conv[0].len() == 128
                && caches.conv[1].len() == 65 * 256
                && caches.conv[2].len() == 33 * 256,
            "streaming cache commit shape"
        );
        session.keys = caches.keys;
        session.values = caches.values;
        session.depthwise = caches.depthwise;
        let [first, second, third] = caches.conv;
        session.conv = [Some(first), Some(second), Some(third)];
        session.key_frames = next_frames;
        session.cumulative += 4;
        session.chunks += 1;
        Ok(())
    }

    fn run_chunk(
        &self,
        session: &NemotronStream,
        mel: &[f32],
        mut taps: Option<&mut StreamChunk>,
        #[cfg(test)] omit: StreamOmit,
    ) -> Result<(CudaSlice<f32>, ChunkCaches)> {
        #[cfg(test)]
        {
            ENCODE_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            ATTENTION_QUERY_ROWS.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        ensure!(
            mel.len().is_multiple_of(128) && mel.iter().all(|value| value.is_finite()),
            "streaming mel is misaligned or non-finite"
        );
        let frames = mel.len() / 128;
        let expected = if session.chunks == 0 { 25 } else { 32 };
        ensure!(
            frames == expected,
            "streaming mel frames {frames} require {expected}"
        );
        #[cfg(test)]
        let window = stream_window(session.cumulative, 4, omit)?;
        #[cfg(not(test))]
        let window = stream_window(session.cumulative, 4)?;
        ensure!(
            session.key_frames == window.cached as usize
                && session.cumulative == session.chunks * 4
                && session.keys.len() == 24
                && session.values.len() == 24
                && session.depthwise.len() == 24
                && session.tables.len() == 15,
            "torn streaming cache: stored {} cumulative {} chunks {}",
            session.key_frames,
            session.cumulative,
            session.chunks
        );
        #[cfg(test)]
        if omit == StreamOmit::Keys {
            ensure!(session.key_frames > 0, "omit keys requires stored keys");
        }
        #[cfg(test)]
        if omit == StreamOmit::Conv {
            ensure!(
                session.conv.iter().all(|frame| frame.is_some()),
                "omit conv requires a stored frame"
            );
        }
        let (attend_rows, _) = attend_span(&window, 4);
        let table = session
            .tables
            .get(table_index(attend_rows)?)
            .context("streaming position table")?;
        let positions = if taps.is_some() {
            PositionRows::Raw(Cow::Borrowed(table))
        } else {
            self.position_rows(attend_rows, || Ok(Cow::Borrowed(table)))?
        };
        let (mut hidden, conv) = self.subsample_stream(mel, session, &window)?;
        ensure!(hidden.len() == 4 * 1024, "streaming subsample rows");
        if let Some(taps) = &mut taps {
            taps.subsample = self.stream.clone_dtoh(&hidden)?;
        }
        let mut keys = Vec::with_capacity(24);
        let mut values = Vec::with_capacity(24);
        let mut depthwise = Vec::with_capacity(24);
        for index in 0..self.blocks.len() {
            let step = self.layer_stream(index, &hidden, session, &window, &positions)?;
            hidden = step.hidden;
            if index == 0
                && let Some(taps) = &mut taps
            {
                taps.layer0 = self.stream.clone_dtoh(&hidden)?;
            }
            keys.push(step.key);
            values.push(step.value);
            depthwise.push(step.depthwise);
        }
        ensure!(hidden.len() == 4 * 1024, "streaming encoder rows");
        Ok((
            hidden,
            ChunkCaches {
                conv,
                keys,
                values,
                depthwise,
            },
        ))
    }

    fn subsample_stream(
        &self,
        input: &[f32],
        session: &NemotronStream,
        window: &StreamWindow,
    ) -> Result<(CudaSlice<f32>, [CudaSlice<f32>; 3])> {
        let mut hidden = self.stream.clone_htod(input)?;
        let mut time = input.len() / 128;
        let mut frequency = 128usize;
        let mut channels = 1usize;
        let mut caches = Vec::with_capacity(3);
        for (index, conv) in self.subsample.conv.iter().enumerate() {
            ensure!(
                hidden.len() == time * frequency * channels,
                "subsampling stage {index} shape"
            );
            let frame = frequency * channels;
            let mut cache = self.stream.alloc_zeros(frame)?;
            self.copy_device(&hidden, (time - 1) * frame, &mut cache, 0, frame)?;
            caches.push(cache);
            let zero_frames = if session.chunks == 0 {
                2
            } else if conv_cache_omitted(window) {
                1
            } else {
                0
            };
            let stored = if zero_frames == 0 {
                Some(
                    session.conv[index]
                        .as_ref()
                        .context("streaming conv cache is missing")?,
                )
            } else {
                None
            };
            let prepended = if let Some(stored) = stored {
                Some(self.time_prepend(&hidden, frequency, channels, Some(stored), 0)?)
            } else {
                ensure!(zero_frames > 0, "streaming conv prepend is empty");
                None
            };
            let mut pads = stream_conv_pads(self.conformer.pad_left, self.conformer.pad_right);
            let kernel_time = if prepended.is_some() {
                time + 1
            } else {
                pads[0] = u32::try_from(zero_frames)?;
                time
            };
            let next_time = conv_out(kernel_time, pads[0], pads[1])?;
            let next_frequency = conv_out(frequency, pads[2], pads[3])?;
            let expect_time = if session.chunks == 0 {
                [13, 7, 4][index]
            } else {
                [16, 8, 4][index]
            };
            let expect_frequency = [65, 33, 17][index];
            ensure!(
                next_time == expect_time && next_frequency == expect_frequency,
                "streaming conv stage {index} produced {next_time}x{next_frequency}"
            );
            let output = self.stream.alloc_zeros(next_time * next_frequency * 256)?;
            let in_channels = if index == 0 { 1u32 } else { 256 };
            let conv_time_u = u32::try_from(kernel_time)?;
            let frequency_u = u32::try_from(frequency)?;
            let next_time_u = u32::try_from(next_time)?;
            let conv_input = prepended.as_ref().unwrap_or(&hidden);
            launch_speech_conv2d(
                &self.stream,
                &self.ops.conv2d,
                SpeechConvLaunch {
                    input: conv_input,
                    weight: &conv.weight,
                    bias: &conv.bias,
                    output: &output,
                    time: conv_time_u,
                    frequency: frequency_u,
                    in_channels,
                    out_channels: 256,
                    groups: in_channels,
                    valid_time: next_time_u,
                    pads,
                },
            )?;
            hidden = output;
            time = next_time;
            frequency = next_frequency;
            channels = 256;
            let spatial = u32::try_from(time * frequency)?;
            if index > 0 {
                hidden = self.linear(&hidden, spatial, &self.subsample.pointwise[index - 1])?;
                let time_u = u32::try_from(time)?;
                let frequency_u = u32::try_from(frequency)?;
                unsafe {
                    self.stream
                        .launch_builder(&self.ops.mask_time)
                        .arg(&hidden)
                        .arg(&spatial)
                        .arg(&time_u)
                        .arg(&frequency_u)
                        .arg(&256u32)
                        .arg(&time_u)
                        .launch(flat(hidden.len()))?;
                }
                note_launch!();
            }
            hidden = self.activate(&hidden, spatial, 256, 0)?;
        }
        ensure!(
            time == 4 && frequency == 17,
            "streaming subsample rows {time} frequency {frequency}"
        );
        let packed = self.stream.alloc_zeros(hidden.len())?;
        unsafe {
            self.stream
                .launch_builder(&self.ops.pack)
                .arg(&hidden)
                .arg(&packed)
                .arg(&u32::try_from(time)?)
                .arg(&u32::try_from(frequency)?)
                .arg(&256u32)
                .launch(flat(packed.len()))?;
        }
        note_launch!();
        let hidden = self.linear(&packed, u32::try_from(time)?, &self.subsample_linear)?;
        let caches: [CudaSlice<f32>; 3] = caches
            .try_into()
            .map_err(|_| anyhow::anyhow!("streaming conv cache count"))?;
        Ok((hidden, caches))
    }

    fn layer_stream(
        &self,
        index: usize,
        input: &CudaSlice<f32>,
        session: &NemotronStream,
        window: &StreamWindow,
        positions: &PositionRows<'_>,
    ) -> Result<LayerStep> {
        let block = self
            .blocks
            .get(index)
            .context("encoder layer outside range")?;
        let rows = 4u32;
        let width = self.conformer.hidden as usize;
        ensure!(
            input.len() == rows as usize * width && block.convolution.depthwise_bias.is_none(),
            "streaming layer input"
        );
        let feed_forward =
            |hidden: &mut CudaSlice<f32>, ff: &FeedForward, scale: f32| -> Result<()> {
                let normalized = self.normalize(hidden, rows, &ff.norm)?;
                let expanded = self.linear(&normalized, rows, &ff.up)?;
                let activated = self.activate(&expanded, rows, 4096, 1)?;
                let delta = self.linear(&activated, rows, &ff.down)?;
                self.residual(hidden, &delta, scale)
            };
        let mut hidden = input.try_clone()?;
        feed_forward(&mut hidden, &block.ff1, 0.5)?;
        let normalized = self.normalize(&hidden, rows, &block.attention_norm)?;
        let q = self.linear(&normalized, rows, &block.attention.q)?;
        let k = self.linear(&normalized, rows, &block.attention.k)?;
        let v = self.linear(&normalized, rows, &block.attention.v)?;
        let (attend_rows, attend_offset) = attend_span(window, rows);
        let relative = positions.for_layer(self, index, attend_rows)?;
        let cached = window.cached as usize;
        ensure!(
            session.keys[index].len() == cached * width
                && session.values[index].len() == cached * width,
            "layer {index} key cache length"
        );
        let mut cat_k = self.stream.alloc_zeros(attend_rows as usize * width)?;
        let mut cat_v = self.stream.alloc_zeros(attend_rows as usize * width)?;
        let dest = cached_key_dest(window, cached * width);
        if copy_cached_keys(window) {
            self.copy_device(&session.keys[index], 0, &mut cat_k, 0, cached * width)?;
            self.copy_device(&session.values[index], 0, &mut cat_v, 0, cached * width)?;
        }
        self.copy_device(&k, 0, &mut cat_k, dest, rows as usize * width)?;
        self.copy_device(&v, 0, &mut cat_v, dest, rows as usize * width)?;
        let core = self.stream.alloc_zeros(hidden.len())?;
        self.attend(AttentionLaunch {
            q: q.slice(..),
            k: &cat_k,
            v: &cat_v,
            relative: &relative,
            bias_u: &block.attention.bias_u,
            bias_v: &block.attention.bias_v,
            mask: &session.mask,
            output: &core,
            rows,
            key_rows: attend_rows,
            query_offset: i64::from(window.query_offset),
            kv_offset: i64::from(attend_offset),
            right_chunks: 0,
            valid_keys: attend_rows,
            lanes: 1,
            left_slide: 0,
        })?;
        let delta = self.linear(&core, rows, &block.attention.o)?;
        self.residual(&mut hidden, &delta, 1.0)?;
        let combined = cached + rows as usize;
        let keep = combined.min(56);
        let drop = combined - keep;
        let carried = cached - drop;
        let mut next_k = self.stream.alloc_zeros(keep * width)?;
        let mut next_v = self.stream.alloc_zeros(keep * width)?;
        self.copy_device(
            &session.keys[index],
            drop * width,
            &mut next_k,
            0,
            carried * width,
        )?;
        self.copy_device(&k, 0, &mut next_k, carried * width, rows as usize * width)?;
        self.copy_device(
            &session.values[index],
            drop * width,
            &mut next_v,
            0,
            carried * width,
        )?;
        self.copy_device(&v, 0, &mut next_v, carried * width, rows as usize * width)?;
        let normalized = self.normalize(&hidden, rows, &block.convolution.norm)?;
        let expanded = self.linear(&normalized, rows, &block.convolution.pointwise1)?;
        let activated = self.activate(&expanded, rows, self.conformer.hidden, 2)?;
        let launch_rows = if session.chunks == 0 || conv_cache_omitted(window) {
            rows
        } else {
            12
        };
        ensure!(
            session.depthwise[index].len() == 8 * width && activated.len() == rows as usize * width,
            "layer {index} depthwise cache"
        );
        let convolved = self.stream.alloc_zeros(launch_rows as usize * width)?;
        if launch_rows == 12 {
            let mut joined = self.stream.alloc_zeros(12 * width)?;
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
        // Rows 8..11 are the 4 kernel-9 outputs of the 12-frame cache concatenation. Rows 0..7 are discarded.
        let kept = if launch_rows == 12 {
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
        let mut next_depth = self.stream.alloc_zeros(8 * width)?;
        self.copy_device(
            &session.depthwise[index],
            4 * width,
            &mut next_depth,
            0,
            4 * width,
        )?;
        self.copy_device(
            &activated,
            0,
            &mut next_depth,
            4 * width,
            rows as usize * width,
        )?;
        ensure!(
            block.convolution.running_mean.is_none() && block.convolution.running_var.is_none(),
            "streaming convolution has batch-norm statistics"
        );
        let normalized = self.normalize_pair(
            &kept,
            rows,
            &block.convolution.conv_weight,
            &block.convolution.conv_bias,
        )?;
        let activated = self.activate(&normalized, rows, self.conformer.hidden, 1)?;
        let delta = self.linear(&activated, rows, &block.convolution.pointwise2)?;
        self.residual(&mut hidden, &delta, 1.0)?;
        feed_forward(&mut hidden, &block.ff2, 0.5)?;
        let output = self.normalize(&hidden, rows, &block.output_norm)?;
        Ok(LayerStep {
            hidden: output,
            key: next_k,
            value: next_v,
            depthwise: next_depth,
        })
    }

    pub(super) fn launch_depthwise(
        &self,
        input: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        mask: &CudaSlice<u8>,
        output: &CudaSlice<f32>,
        rows: u32,
        lanes: u32,
    ) -> Result<()> {
        ensure!(
            input.len() == lanes as usize * rows as usize * self.conformer.hidden as usize
                && output.len() == input.len()
                && mask.len() >= rows as usize,
            "depthwise launch shape"
        );
        unsafe {
            self.stream
                .launch_builder(&self.ops.depthwise)
                .arg(input)
                .arg(weight)
                .arg(mask)
                .arg(output)
                .arg(&rows)
                .arg(&self.conformer.hidden)
                .arg(&self.conformer.conv_kernel)
                .arg(&self.conformer.depthwise_left)
                .arg(&lanes)
                .launch(flat(output.len()))?;
        }
        note_launch!();
        Ok(())
    }
}
