use super::*;

impl ParakeetTdt {
    pub fn load(directory: &Path, device: &Device) -> Result<Self> {
        let spec = ParakeetSpec::read(directory)?;
        let speech = cubin::module(&device.ctx, "speech_ops")?;
        let vision = cubin::module(&device.ctx, "vision_ops")?;
        let encoder = ParakeetEncoder::load_with_modules(
            MappedCheckpoint::open(directory)?,
            device,
            &spec.conformer(),
            &speech,
            &vision,
        )?;
        let checkpoint = MappedCheckpoint::open(directory)?;
        let stream = Arc::clone(&encoder.stream);
        let hidden = spec.decoder_hidden as usize;
        let vocab = spec.vocab as usize;
        let gate = 4 * hidden;
        let joint_width = vocab + spec.durations.len();
        let embedding = tensor(
            &checkpoint,
            &stream,
            "decoder.embedding.weight",
            &[vocab, hidden],
        )?;
        let mut layers = Vec::with_capacity(spec.decoder_layers as usize);
        for index in 0..spec.decoder_layers {
            layers.push(LstmLayer {
                input: Linear {
                    weight: tensor(
                        &checkpoint,
                        &stream,
                        &format!("decoder.lstm.weight_ih_l{index}"),
                        &[gate, hidden],
                    )?,
                    bias: None,
                    output: 4 * spec.decoder_hidden,
                    input: spec.decoder_hidden,
                },
                recurrent: Linear {
                    weight: tensor(
                        &checkpoint,
                        &stream,
                        &format!("decoder.lstm.weight_hh_l{index}"),
                        &[gate, hidden],
                    )?,
                    bias: None,
                    output: 4 * spec.decoder_hidden,
                    input: spec.decoder_hidden,
                },
                bias_ih: tensor(
                    &checkpoint,
                    &stream,
                    &format!("decoder.lstm.bias_ih_l{index}"),
                    &[gate],
                )?,
                bias_hh: tensor(
                    &checkpoint,
                    &stream,
                    &format!("decoder.lstm.bias_hh_l{index}"),
                    &[gate],
                )?,
                hidden: stream.alloc_zeros(hidden)?,
                cell: stream.alloc_zeros(hidden)?,
                input_gates: stream.alloc_zeros(gate)?,
                recurrent_gates: stream.alloc_zeros(gate)?,
            });
        }
        let decoder_projector = linear(
            &checkpoint,
            &stream,
            "decoder.decoder_projector",
            spec.decoder_hidden,
            spec.decoder_hidden,
            true,
        )?;
        let encoder_projector = linear(
            &checkpoint,
            &stream,
            "encoder_projector",
            spec.decoder_hidden,
            spec.hidden,
            true,
        )?;
        let joint = linear(
            &checkpoint,
            &stream,
            "joint.head",
            u32::try_from(joint_width)?,
            spec.decoder_hidden,
            true,
        )?;
        let input = stream.alloc_zeros(hidden)?;
        let cache = stream.alloc_zeros(hidden)?;
        let joint_frame = stream.alloc_zeros(hidden)?;
        let joint_sum = stream.alloc_zeros(hidden)?;
        let joint_activated = stream.alloc_zeros(hidden)?;
        let joint_logits = stream.alloc_zeros(joint_width)?;
        let selection = stream.alloc_zeros(2)?;
        let step_index = stream.alloc_zeros::<i32>(2)?;
        let gather = cubin::bind(&vision, "vision_ops", "vision_row_gather_f32")?;
        let indexed_add_relu = cubin::bind(&speech, "speech_ops", "speech_indexed_add_relu_f32")?;
        stream.synchronize()?;
        device.finish_upload()?;
        Ok(Self {
            encoder,
            spec,
            embedding,
            lstm: layers,
            decoder_projector,
            encoder_projector,
            joint,
            input,
            cache,
            joint_frame,
            joint_sum,
            joint_activated,
            joint_logits,
            selection,
            step_index,
            gather,
            indexed_add_relu,
            step_graphs: None,
            projected: None,
            initialized: false,
            #[cfg(test)]
            eager_steps: std::cell::Cell::new(false),
            #[cfg(test)]
            graph_captures: std::cell::Cell::new(0),
            #[cfg(test)]
            graph_launches: std::cell::Cell::new(0),
            #[cfg(test)]
            lstm_calls: std::cell::Cell::new(0),
        })
    }

    pub fn reset(&mut self) -> Result<()> {
        self.step_graphs = None;
        self.projected = None;
        self.reset_state()
    }

    fn reset_state(&mut self) -> Result<()> {
        for layer in &mut self.lstm {
            self.encoder.stream.memset_zeros(&mut layer.hidden)?;
            self.encoder.stream.memset_zeros(&mut layer.cell)?;
            self.encoder.stream.memset_zeros(&mut layer.input_gates)?;
            self.encoder
                .stream
                .memset_zeros(&mut layer.recurrent_gates)?;
        }
        self.encoder.stream.memset_zeros(&mut self.input)?;
        self.encoder.stream.memset_zeros(&mut self.cache)?;
        self.encoder.stream.memset_zeros(&mut self.joint_frame)?;
        self.encoder.stream.memset_zeros(&mut self.joint_sum)?;
        self.encoder
            .stream
            .memset_zeros(&mut self.joint_activated)?;
        self.encoder.stream.memset_zeros(&mut self.joint_logits)?;
        self.encoder.stream.memset_zeros(&mut self.selection)?;
        self.encoder.stream.memset_zeros(&mut self.step_index)?;
        self.initialized = false;
        #[cfg(test)]
        self.lstm_calls.set(0);
        Ok(())
    }

    #[cfg(test)]
    pub fn set_prediction_state(&mut self, hidden: &[f32], cell: &[f32]) -> Result<()> {
        let width = self.spec.decoder_hidden as usize;
        let layers = self.spec.decoder_layers as usize;
        ensure!(
            hidden.len() == width * layers && cell.len() == width * layers,
            "prediction state extent differs from decoder geometry"
        );
        for (index, layer) in self.lstm.iter_mut().enumerate() {
            self.encoder.stream.memcpy_htod(
                &hidden[index * width..(index + 1) * width],
                &mut layer.hidden,
            )?;
            self.encoder
                .stream
                .memcpy_htod(&cell[index * width..(index + 1) * width], &mut layer.cell)?;
        }
        self.initialized = true;
        Ok(())
    }

    #[cfg(test)]
    pub fn set_joint_state(
        &mut self,
        hidden: &[f32],
        cell: &[f32],
        prediction_output: &[f32],
    ) -> Result<()> {
        self.set_prediction_state(hidden, cell)?;
        let width = self.spec.decoder_hidden as usize;
        ensure!(
            prediction_output.len() == width
                && prediction_output.iter().all(|value| value.is_finite()),
            "prediction output extent differs from decoder hidden size"
        );
        self.encoder
            .stream
            .memcpy_htod(prediction_output, &mut self.cache)?;
        Ok(())
    }

    fn predict_cached(&mut self, token: u32) -> Result<()> {
        ensure!(
            token < self.spec.vocab,
            "prediction token outside vocabulary"
        );
        if self.initialized && token == self.spec.blank {
            return Ok(());
        }
        let width = self.spec.decoder_hidden as usize;
        let start = token as usize * width;
        self.encoder
            .stream
            .memcpy_dtod(&self.embedding.slice(start..start + width), &mut self.input)?;
        self.predict_from_input()?;
        self.initialized = true;
        #[cfg(test)]
        self.lstm_calls.set(self.lstm_calls.get() + self.lstm.len());
        Ok(())
    }

    fn predict_from_input(&mut self) -> Result<()> {
        let width = self.spec.decoder_hidden as usize;
        for index in 0..self.lstm.len() {
            let (previous, current) = self.lstm.split_at_mut(index);
            let layer = &mut current[0];
            let input = if index == 0 {
                &self.input
            } else {
                &previous[index - 1].hidden
            };
            self.encoder
                .linear_into(input, 1, &layer.input, &mut layer.input_gates)?;
            self.encoder.linear_into(
                &layer.hidden,
                1,
                &layer.recurrent,
                &mut layer.recurrent_gates,
            )?;
            unsafe {
                self.encoder
                    .stream
                    .launch_builder(&self.encoder.ops.lstm)
                    .arg(&layer.input_gates)
                    .arg(&layer.recurrent_gates)
                    .arg(&layer.bias_ih)
                    .arg(&layer.bias_hh)
                    .arg(&layer.cell)
                    .arg(&layer.hidden)
                    .arg(&self.spec.decoder_hidden)
                    .launch(flat(width))?;
            }
        }
        let last = self.lstm.last().context("prediction LSTM stack empty")?;
        self.encoder
            .linear_into(&last.hidden, 1, &self.decoder_projector, &mut self.cache)?;
        Ok(())
    }

    fn gather_row(
        stream: &Arc<CudaStream>,
        gather: &CudaFunction,
        table: &CudaSlice<f32>,
        index: &CudaSlice<i32>,
        which: usize,
        output: &mut CudaSlice<f32>,
        in_rows: u32,
    ) -> Result<()> {
        let width = u32::try_from(output.len()).context("tdt gather width")?;
        ensure!(
            which < index.len()
                && table.len() == in_rows as usize * output.len()
                && output.len() == width as usize,
            "tdt gather shape"
        );
        let rows = 1u32;
        let view = index.slice(which..which + 1);
        unsafe {
            stream
                .launch_builder(gather)
                .arg(table)
                .arg(&view)
                .arg(&*output)
                .arg(&rows)
                .arg(&in_rows)
                .arg(&width)
                .launch(flat(output.len()))?;
        }
        Ok(())
    }

    fn gather_embedding(&mut self) -> Result<()> {
        Self::gather_row(
            &self.encoder.stream,
            &self.gather,
            &self.embedding,
            &self.step_index,
            0,
            &mut self.input,
            self.spec.vocab,
        )
    }

    fn write_indices(&mut self, token: u32, frame: usize) -> Result<()> {
        let token = i32::try_from(token).context("tdt token index")?;
        let frame = i32::try_from(frame).context("tdt frame index")?;
        let indices = [token, frame];
        self.encoder
            .stream
            .memcpy_htod(indices.as_slice(), &mut self.step_index)?;
        Ok(())
    }

    pub fn predict(&mut self, token: u32) -> Result<Vec<f32>> {
        self.predict_cached(token)?;
        Ok(self.encoder.stream.clone_dtoh(&self.cache)?)
    }

    pub fn prediction_state(&self) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let mut hidden = Vec::with_capacity(
            self.spec.decoder_layers as usize * self.spec.decoder_hidden as usize,
        );
        let mut cell = Vec::with_capacity(
            self.spec.decoder_layers as usize * self.spec.decoder_hidden as usize,
        );
        for layer in &self.lstm {
            hidden.extend(self.encoder.stream.clone_dtoh(&layer.hidden)?);
            cell.extend(self.encoder.stream.clone_dtoh(&layer.cell)?);
        }
        Ok((self.encoder.stream.clone_dtoh(&self.cache)?, hidden, cell))
    }

    pub fn project_encoder(&self, input: &[f32]) -> Result<Vec<f32>> {
        let width = self.spec.hidden as usize;
        ensure!(
            !input.is_empty()
                && input.len().is_multiple_of(width)
                && input.iter().all(|value| value.is_finite()),
            "invalid encoder projection input"
        );
        let input = self.encoder.stream.clone_htod(input)?;
        let output = self.encoder.linear(
            &input,
            u32::try_from(input.len() / width)?,
            &self.encoder_projector,
        )?;
        Ok(self.encoder.stream.clone_dtoh(&output)?)
    }

    pub fn joint(&mut self, encoder_frame: &[f32]) -> Result<Vec<f32>> {
        let width = self.spec.decoder_hidden as usize;
        ensure!(
            encoder_frame.len() == width && encoder_frame.iter().all(|value| value.is_finite()),
            "joint encoder frame extent differs from decoder hidden size"
        );
        self.encoder
            .stream
            .memcpy_htod(encoder_frame, &mut self.joint_frame)?;
        self.encoder
            .stream
            .memcpy_dtod(&self.cache, &mut self.joint_sum)?;
        self.encoder
            .residual(&mut self.joint_sum, &self.joint_frame, 1.0)?;
        self.encoder.activate_into(
            &self.joint_sum,
            1,
            self.spec.decoder_hidden,
            0,
            &mut self.joint_activated,
        )?;
        self.encoder.linear_into(
            &self.joint_activated,
            1,
            &self.joint,
            &mut self.joint_logits,
        )?;
        Ok(self.encoder.stream.clone_dtoh(&self.joint_logits)?)
    }

    fn joint_device(&mut self, physical_rows: usize) -> Result<()> {
        let width = self.spec.decoder_hidden;
        let in_rows = u32::try_from(physical_rows).context("tdt projected rows")?;
        let projected = self
            .projected
            .as_ref()
            .context("decode projector missing")?;
        ensure!(
            in_rows > 0
                && width > 0
                && physical_rows.checked_mul(width as usize) == Some(projected.len())
                && self.cache.len() == width as usize
                && self.joint_activated.len() == width as usize
                && self.step_index.len() == 2,
            "tdt indexed joint shape"
        );
        let frame = self.step_index.slice(1..2);
        unsafe {
            self.encoder
                .stream
                .launch_builder(&self.indexed_add_relu)
                .arg(projected)
                .arg(&frame)
                .arg(&self.cache)
                .arg(&mut self.joint_activated)
                .arg(&in_rows)
                .arg(&width)
                .launch(flat(width as usize))?;
        }
        self.encoder.linear_into(
            &self.joint_activated,
            1,
            &self.joint,
            &mut self.joint_logits,
        )?;
        self.launch_argmax()
    }

    fn launch_argmax(&mut self) -> Result<()> {
        let vocab = self.spec.vocab as usize;
        let joint_width = vocab + self.spec.durations.len();
        let token_logits = self.joint_logits.slice(..vocab);
        let duration_logits = self.joint_logits.slice(vocab..joint_width);
        unsafe {
            self.encoder
                .stream
                .launch_builder(&self.encoder.ops.argmax)
                .arg(&token_logits)
                .arg(&mut self.selection.slice_mut(0..1))
                .arg(&(token_logits.len() as i32))
                .launch(super::ops::grid(1, 1024))?;
            self.encoder
                .stream
                .launch_builder(&self.encoder.ops.argmax)
                .arg(&duration_logits)
                .arg(&mut self.selection.slice_mut(1..2))
                .arg(&(duration_logits.len() as i32))
                .launch(super::ops::grid(1, 1024))?;
        }
        Ok(())
    }

    fn read_selection(&self) -> Result<(u32, u32)> {
        let selected = self.encoder.stream.clone_dtoh(&self.selection)?;
        Ok((selected[0], selected[1]))
    }

    fn token_body(&mut self, physical_rows: usize) -> Result<()> {
        self.gather_embedding()?;
        self.predict_from_input()?;
        self.joint_device(physical_rows)
    }

    fn blank_body(&mut self, physical_rows: usize) -> Result<()> {
        self.joint_device(physical_rows)
    }

    fn capture_step(&mut self, token_step: bool, physical_rows: usize) -> Result<CudaGraph> {
        #[cfg(all(test, feature = "cuda"))]
        let _capture = super::profile::Range::new(true, c"parakeet.tdt.step_capture");
        self.encoder.stream.begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )?;
        let recorded = if token_step {
            self.token_body(physical_rows)
        } else {
            self.blank_body(physical_rows)
        };
        let captured = crate::backend::cuda::ops::linear::skinny_fault::end_capture(
            self.encoder.stream.clone(),
            cudarc::driver::sys::CUgraphInstantiate_flags(0),
        );
        recorded.context("tdt step graph body")?;
        let graph = captured?.context("empty tdt step graph")?;
        graph.upload().context("tdt step graph upload")?;
        self.encoder.stream.synchronize()?;
        #[cfg(test)]
        self.graph_captures.set(self.graph_captures.get() + 1);
        Ok(graph)
    }

    fn replay_step(&mut self, token_step: bool, #[cfg(test)] physical_rows: usize) -> Result<()> {
        #[cfg(test)]
        if self.eager_steps.get() {
            return if token_step {
                self.token_body(physical_rows)
            } else {
                self.blank_body(physical_rows)
            };
        }
        let (token, blank) = self
            .step_graphs
            .as_ref()
            .context("tdt step graphs missing")?;
        let graph = if token_step { token } else { blank };
        graph.launch().context("tdt step graph launch")?;
        #[cfg(test)]
        self.graph_launches.set(self.graph_launches.get() + 1);
        Ok(())
    }

    fn decode_with(
        &mut self,
        input: &[f32],
        valid: usize,
        mut on_step: impl FnMut(&Self),
    ) -> Result<TdtTrajectory> {
        #[cfg(all(test, feature = "cuda"))]
        let _request = super::profile::Range::new(true, c"parakeet.decode.request");
        self.reset_state()?;
        #[cfg(test)]
        self.encoder.reset_encode_calls();
        let encoded = self.encoder.encode_device(input, valid, 0)?;
        let valid_rows = encoded.valid;
        #[cfg(all(test, feature = "cuda"))]
        let handoff = super::profile::Range::new(true, c"speech.tdt.handoff");
        self.encoder.check_device_encoder(&encoded.hidden)?;
        let physical_rows = encoded.mask.len();
        ensure!(
            valid_rows > 0 && valid_rows <= physical_rows,
            "decode valid encoder rows outside projected extent"
        );
        let rows = u32::try_from(physical_rows).context("tdt projected rows")?;
        let capacity = decode_capacity(self.spec.max_symbols as usize, physical_rows)?;
        let elements = physical_rows
            .checked_mul(self.spec.decoder_hidden as usize)
            .context("tdt projected extent overflow")?;
        if self
            .projected
            .as_ref()
            .is_none_or(|buf| buf.len() != elements)
        {
            self.step_graphs = None;
            self.projected = Some(self.encoder.stream.alloc_zeros(elements)?);
        }
        let projection = self.projected.as_mut().context("tdt projection missing")?;
        self.encoder
            .linear_into(&encoded.hidden, rows, &self.encoder_projector, projection)?;
        drop(encoded);
        #[cfg(all(test, feature = "cuda"))]
        drop(handoff);
        self.encoder.stream.synchronize()?;
        #[cfg(test)]
        let eager = self.eager_steps.get();
        #[cfg(not(test))]
        let eager = false;
        if !eager && self.step_graphs.is_none() {
            let token = self.capture_step(true, physical_rows)?;
            let blank = self.capture_step(false, physical_rows)?;
            self.step_graphs = Some((token, blank));
        }
        let mut trajectory = TdtTrajectory {
            tokens: Vec::with_capacity(capacity),
            durations: Vec::with_capacity(capacity),
            frames: Vec::with_capacity(capacity),
            capacity,
        };
        trajectory.tokens.push(self.spec.blank);
        trajectory.durations.push(0);
        trajectory.frames.push(0);
        let mut token = self.spec.blank;
        let mut frame = 0usize;
        while frame < valid_rows {
            let token_step = !(self.initialized && token == self.spec.blank);
            self.write_indices(token, frame)?;
            self.replay_step(
                token_step,
                #[cfg(test)]
                physical_rows,
            )?;
            if token_step {
                self.initialized = true;
                #[cfg(test)]
                self.lstm_calls.set(self.lstm_calls.get() + self.lstm.len());
            }
            on_step(self);
            let (selected, raw_duration) = self.read_selection()?;
            decode_admit(trajectory.tokens.len(), capacity).with_context(|| {
                format!(
                    "decode capacity state: frame={frame} token={selected} initialized={}",
                    self.initialized
                )
            })?;
            let duration = duration_step(selected == self.spec.blank, raw_duration);
            trajectory.tokens.push(selected);
            trajectory.durations.push(duration);
            trajectory.frames.push(frame);
            let next_frame = frame
                .checked_add(duration as usize)
                .context("decode frame overflow")?;
            if selected == self.spec.eos || next_frame >= valid_rows {
                break;
            }
            token = selected;
            frame = next_frame;
        }
        ensure!(
            trajectory.tokens.len() == trajectory.durations.len()
                && trajectory.tokens.len() == trajectory.frames.len(),
            "decode trajectory lengths differ"
        );
        Ok(trajectory)
    }

    pub fn decode(&mut self, input: &[f32], valid: usize) -> Result<TdtTrajectory> {
        self.decode_with(input, valid, |_| {})
    }

    #[cfg(test)]
    pub fn decode_trace(
        &mut self,
        input: &[f32],
        valid: usize,
    ) -> Result<(TdtTrajectory, Vec<Vec<f32>>)> {
        let mut logits = Vec::new();
        let trajectory = self.decode_with(input, valid, |this| {
            logits.push(
                this.encoder
                    .stream
                    .clone_dtoh(&this.joint_logits)
                    .expect("joint logits readback"),
            );
        })?;
        Ok((trajectory, logits))
    }

    #[cfg(test)]
    pub fn encoder_call_count(&self) -> u64 {
        self.encoder.encode_calls()
    }

    #[cfg(test)]
    pub fn lstm_call_count(&self) -> usize {
        self.lstm_calls.get()
    }

    #[cfg(test)]
    pub fn set_eager_steps(&self, eager: bool) {
        self.eager_steps.set(eager);
    }

    #[cfg(test)]
    pub fn graph_captures(&self) -> u64 {
        self.graph_captures.get()
    }

    #[cfg(test)]
    pub fn graph_launches(&self) -> u64 {
        self.graph_launches.get()
    }
}
