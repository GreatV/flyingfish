use super::*;

impl ParakeetEncoder {
    pub(crate) fn linear(
        &self,
        input: &impl DevicePtr<f32>,
        rows: u32,
        weight: &Linear,
    ) -> Result<CudaSlice<f32>> {
        ensure!(rows > 0 && weight.output > 0, "empty linear output");
        let count = (rows as usize)
            .checked_mul(weight.output as usize)
            .context("linear output extent overflow")?;
        std::alloc::Layout::array::<f32>(count).context("linear output byte extent overflow")?;
        // The beta-zero GEMM initializes the entire dense output on this stream.
        let mut output = unsafe { self.stream.alloc(count)? };
        self.linear_into(input, rows, weight, &mut output)?;
        Ok(output)
    }

    pub(crate) fn lane_linear(
        &self,
        input: &CudaSlice<f32>,
        rows: u32,
        canonical: u32,
        weight: &Linear,
    ) -> Result<CudaSlice<f32>> {
        let mut output = self
            .stream
            .alloc_zeros(rows as usize * weight.output as usize)?;
        self.lane_linear_into(input, rows, canonical, weight, &mut output)?;
        Ok(output)
    }

    pub(crate) fn linear_into(
        &self,
        input: &impl DevicePtr<f32>,
        rows: u32,
        weight: &Linear,
        output: &mut CudaSlice<f32>,
    ) -> Result<()> {
        self.linear_into_algo(
            input,
            rows,
            weight,
            output,
            cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
        )
    }

    /// Row-invariant GEMM for the multitalker lane stack and shared RNNT:
    /// Multitalker pads below the canonical four-lane count; single-lane callers
    /// use one row with no padding.
    pub(crate) fn lane_linear_into(
        &self,
        input: &CudaSlice<f32>,
        rows: u32,
        canonical: u32,
        weight: &Linear,
        output: &mut CudaSlice<f32>,
    ) -> Result<()> {
        ensure!(
            rows > 0 && canonical >= rows && (canonical == rows || canonical.is_multiple_of(4)),
            "lane GEMM rows {rows} vs canonical {canonical}"
        );
        if canonical == rows {
            self.linear_into_algo(input, rows, weight, output, LANE_GEMM_ALGO)?;
            return Ok(());
        }
        ensure!(
            input.len() == rows as usize * weight.input as usize
                && output.len() == rows as usize * weight.output as usize,
            "lane GEMM buffer shape mismatch before padding"
        );
        let mut padded_in = self
            .stream
            .alloc_zeros(canonical as usize * weight.input as usize)?;
        self.copy_device(input, 0, &mut padded_in, 0, input.len())?;
        let mut padded_out = self
            .stream
            .alloc_zeros(canonical as usize * weight.output as usize)?;
        self.linear_into_algo(
            &padded_in,
            canonical,
            weight,
            &mut padded_out,
            LANE_GEMM_ALGO,
        )?;
        self.copy_device(
            &padded_out,
            0,
            output,
            0,
            rows as usize * weight.output as usize,
        )?;
        Ok(())
    }

    fn linear_into_algo(
        &self,
        input: &impl DevicePtr<f32>,
        rows: u32,
        weight: &Linear,
        output: &mut CudaSlice<f32>,
        algo: cublas_sys::cublasGemmAlgo_t,
    ) -> Result<()> {
        ensure!(rows > 0, "linear requires rows");
        ensure!(
            input.len() == rows as usize * weight.input as usize
                && output.len() == rows as usize * weight.output as usize,
            "linear buffer shape mismatch"
        );
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let count = output.len();
        let (destination, _write) = output.device_ptr_mut(&self.stream);
        unsafe {
            cublas_sys::cublasGemmEx(
                *self.blas.handle(),
                cublas_sys::cublasOperation_t::CUBLAS_OP_T,
                cublas_sys::cublasOperation_t::CUBLAS_OP_N,
                weight.output as i32,
                rows as i32,
                weight.input as i32,
                (&alpha as *const f32).cast(),
                weight.weight.device_ptr(&self.stream).0 as *const core::ffi::c_void,
                cublas_sys::cudaDataType_t::CUDA_R_32F,
                weight.input as i32,
                input.device_ptr(&self.stream).0 as *const core::ffi::c_void,
                cublas_sys::cudaDataType_t::CUDA_R_32F,
                weight.input as i32,
                (&beta as *const f32).cast(),
                destination as *mut core::ffi::c_void,
                cublas_sys::cudaDataType_t::CUDA_R_32F,
                weight.output as i32,
                cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                algo,
            )
            .result()?;
        }
        note_launch!();
        if let Some(bias) = &weight.bias {
            unsafe {
                self.stream
                    .launch_builder(&self.ops.bias)
                    .arg(&destination)
                    .arg(bias)
                    .arg(&destination)
                    .arg(&rows)
                    .arg(&weight.output)
                    .launch(flat(count))?;
            }
            note_launch!();
        }
        Ok(())
    }

    pub(super) fn activate(
        &self,
        input: &CudaSlice<f32>,
        rows: u32,
        width: u32,
        mode: i32,
    ) -> Result<CudaSlice<f32>> {
        let mut output = self.stream.alloc_zeros(if mode == 2 {
            input.len() / 2
        } else {
            input.len()
        })?;
        self.activate_into(input, rows, width, mode, &mut output)?;
        Ok(output)
    }

    pub(crate) fn activate_into(
        &self,
        input: &CudaSlice<f32>,
        rows: u32,
        width: u32,
        mode: i32,
        output: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let expected = rows as usize * width as usize * if mode == 2 { 2 } else { 1 };
        ensure!(
            input.len() == expected,
            "activation shape mismatch: rows={rows} width={width} mode={mode} input={} expected={expected}",
            input.len()
        );
        ensure!(
            output.len()
                == if mode == 2 {
                    input.len() / 2
                } else {
                    input.len()
                },
            "activation output shape mismatch"
        );
        unsafe {
            self.stream
                .launch_builder(&self.ops.activation)
                .arg(input)
                .arg(output)
                .arg(&rows)
                .arg(&width)
                .arg(&mode)
                .launch(flat(input.len()))?;
        }
        note_launch!();
        Ok(())
    }

    pub(super) fn normalize(
        &self,
        input: &CudaSlice<f32>,
        rows: u32,
        norm: &Norm,
    ) -> Result<CudaSlice<f32>> {
        self.normalize_pair(input, rows, &norm.weight, &norm.bias)
    }

    pub(super) fn normalize_pair(
        &self,
        input: &CudaSlice<f32>,
        rows: u32,
        weight: &CudaSlice<f32>,
        bias: &CudaSlice<f32>,
    ) -> Result<CudaSlice<f32>> {
        let output = self.stream.alloc_zeros(input.len())?;
        let width = self.conformer.hidden;
        unsafe {
            self.stream
                .launch_builder(&self.ops.layer_norm)
                .arg(input)
                .arg(weight)
                .arg(bias)
                .arg(&output)
                .arg(&rows)
                .arg(&1u32)
                .arg(&width)
                .arg(&u64::from(width))
                .arg(&u64::from(width))
                .arg(&1u64)
                .arg(&u64::from(width))
                .arg(&u64::from(width))
                .arg(&1u64)
                .arg(&1e-5f32)
                .launch(super::ops::grid(rows as usize, 256))?;
        }
        note_launch!();
        Ok(output)
    }

    pub(crate) fn residual(
        &self,
        hidden: &mut CudaSlice<f32>,
        delta: &CudaSlice<f32>,
        scale: f32,
    ) -> Result<()> {
        let count = hidden.len() as u64;
        unsafe {
            self.stream
                .launch_builder(&self.ops.residual)
                .arg(&*hidden)
                .arg(delta)
                .arg(&*hidden)
                .arg(&count)
                .arg(&scale)
                .launch(flat(hidden.len()))?;
        }
        note_launch!();
        Ok(())
    }

    /// Host-side row count of the pre-encode for a `[frames, 128]` window: the
    /// three conv stages' time shrink, mirroring `subsample_device`.
    pub(crate) fn multitalker_subsample_rows(&self, frames: usize) -> Result<usize> {
        let left = self.conformer.pad_left;
        let right = self.conformer.pad_right;
        conv_out(
            conv_out(conv_out(frames, left, right)?, left, right)?,
            left,
            right,
        )
    }

    pub(super) fn subsample_device(&self, input: &[f32], valid: usize) -> Result<EncodedRows> {
        ensure!(
            valid > 0
                && valid * 128 <= input.len()
                && input.len().is_multiple_of(128)
                && input.iter().all(|value| value.is_finite()),
            "invalid mel extent or non-finite input"
        );
        let mut hidden = self.stream.clone_htod(input)?;
        let mut time = input.len() / 128;
        let mut frequency = 128usize;
        let mut current_valid = valid;
        let pad_left = self.conformer.pad_left;
        let pad_right = self.conformer.pad_right;
        for (index, conv) in self.subsample.conv.iter().enumerate() {
            let next_time = conv_out(time, pad_left, pad_right)?;
            let next_frequency = conv_out(frequency, pad_left, pad_right)?;
            let next_valid = conv_out(current_valid, pad_left, pad_right)?;
            let output = self.stream.alloc_zeros(next_time * next_frequency * 256)?;
            let in_channels = if index == 0 { 1u32 } else { 256 };
            let groups = if index == 0 { 1u32 } else { 256 };
            launch_speech_conv2d(
                &self.stream,
                &self.ops.conv2d,
                SpeechConvLaunch {
                    input: &hidden,
                    weight: &conv.weight,
                    bias: &conv.bias,
                    output: &output,
                    time: u32::try_from(time)?,
                    frequency: u32::try_from(frequency)?,
                    in_channels,
                    out_channels: 256,
                    groups,
                    valid_time: u32::try_from(next_valid)?,
                    pads: [pad_left, pad_right, pad_left, pad_right],
                },
            )?;
            hidden = output;
            time = next_time;
            frequency = next_frequency;
            current_valid = next_valid;
            let spatial = u32::try_from(time * frequency)?;
            if index > 0 {
                hidden = self.linear(&hidden, spatial, &self.subsample.pointwise[index - 1])?;
                unsafe {
                    self.stream
                        .launch_builder(&self.ops.mask_time)
                        .arg(&hidden)
                        .arg(&spatial)
                        .arg(&u32::try_from(time)?)
                        .arg(&u32::try_from(frequency)?)
                        .arg(&256u32)
                        .arg(&u32::try_from(current_valid)?)
                        .launch(flat(hidden.len()))?;
                }
                note_launch!();
            }
            hidden = self.activate(&hidden, spatial, 256, 0)?;
        }
        ensure!(
            frequency * 256 == self.subsample_linear.input as usize,
            "packed frequency {frequency} does not match linear input {}",
            self.subsample_linear.input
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
        let mask = (0..time)
            .map(|index| u8::from(index < current_valid))
            .collect();
        Ok(EncodedRows {
            hidden,
            mask,
            valid: current_valid,
        })
    }

    /// Input is `[frames, 128]`. Output is the subsampled `[rows, 1024]` and its mask.
    pub fn subsample(&self, input: &[f32], valid: usize) -> Result<(Vec<f32>, Vec<u8>)> {
        let output = self.subsample_device(input, valid)?;
        Ok((self.stream.clone_dtoh(&output.hidden)?, output.mask))
    }

    pub(super) fn positions(&self, rows: usize) -> Result<Vec<f32>> {
        position_rows_fit(rows, self.conformer.max_position)?;
        relative_positions(rows, self.conformer.hidden as usize)
    }

    fn check_right(&self, right_chunks: u32) -> Result<()> {
        ensure!(right_chunks <= 1, "right_chunks {right_chunks} exceeds 1");
        ensure!(
            self.conformer.chunk_size > 0 || right_chunks == 0,
            "right_chunks requires a chunk mask"
        );
        Ok(())
    }

    fn layer_device(
        &self,
        index: usize,
        input: &CudaSlice<f32>,
        mask: &CudaSlice<u8>,
        positions: &CudaSlice<f32>,
        right_chunks: u32,
    ) -> Result<CudaSlice<f32>> {
        self.check_right(right_chunks)?;
        let block = self
            .blocks
            .get(index)
            .context("encoder layer outside range")?;
        let rows = u32::try_from(mask.len())?;
        ensure!(
            rows > 0
                && input.len() == rows as usize * self.conformer.hidden as usize
                && positions.len() == (2 * rows - 1) as usize * self.conformer.hidden as usize,
            "encoder layer input, mask or position shape mismatch"
        );
        let feed_forward =
            |hidden: &mut CudaSlice<f32>, ff: &FeedForward, scale: f32| -> Result<()> {
                let normalized = self.normalize(hidden, rows, &ff.norm)?;
                let expanded = self.linear(&normalized, rows, &ff.up)?;
                let activated = self.activate(&expanded, rows, self.conformer.hidden * 4, 1)?;
                let delta = self.linear(&activated, rows, &ff.down)?;
                self.residual(hidden, &delta, scale)
            };
        let mut hidden = input.try_clone()?;
        feed_forward(&mut hidden, &block.ff1, 0.5)?;
        let normalized = self.normalize(&hidden, rows, &block.attention_norm)?;
        let q = self.linear(&normalized, rows, &block.attention.q)?;
        let k = self.linear(&normalized, rows, &block.attention.k)?;
        let v = self.linear(&normalized, rows, &block.attention.v)?;
        let relative = self.linear(positions, 2 * rows - 1, &block.attention.relative)?;
        let core = self.stream.alloc_zeros(hidden.len())?;
        self.attend(AttentionLaunch {
            q: q.slice(..),
            k: &k,
            v: &v,
            relative: &relative,
            bias_u: &block.attention.bias_u,
            bias_v: &block.attention.bias_v,
            mask,
            output: &core,
            rows,
            key_rows: rows,
            query_offset: 0,
            kv_offset: 0,
            right_chunks,
            valid_keys: rows,
            lanes: 1,
            left_slide: 0,
        })?;
        let delta = self.linear(&core, rows, &block.attention.o)?;
        self.residual(&mut hidden, &delta, 1.0)?;
        let normalized = self.normalize(&hidden, rows, &block.convolution.norm)?;
        let expanded = self.linear(&normalized, rows, &block.convolution.pointwise1)?;
        let activated = self.activate(&expanded, rows, self.conformer.hidden, 2)?;
        let convolved: CudaSlice<f32> = self.stream.alloc_zeros(hidden.len())?;
        unsafe {
            self.stream
                .launch_builder(&self.ops.depthwise)
                .arg(&activated)
                .arg(&block.convolution.depthwise)
                .arg(mask)
                .arg(&convolved)
                .arg(&rows)
                .arg(&self.conformer.hidden)
                .arg(&self.conformer.conv_kernel)
                .arg(&self.conformer.depthwise_left)
                .arg(&1u32)
                .launch(flat(convolved.len()))?;
        }
        note_launch!();
        if let Some(bias) = &block.convolution.depthwise_bias {
            unsafe {
                self.stream
                    .launch_builder(&self.ops.bias)
                    .arg(&convolved)
                    .arg(bias)
                    .arg(&convolved)
                    .arg(&rows)
                    .arg(&self.conformer.hidden)
                    .launch(flat(convolved.len()))?;
            }
            note_launch!();
        }
        let normalized = if self.conformer.conv_batch_norm {
            let mean = block
                .convolution
                .running_mean
                .as_ref()
                .context("batch-norm convolution is missing running_mean")?;
            let variance = block
                .convolution
                .running_var
                .as_ref()
                .context("batch-norm convolution is missing running_var")?;
            let normalized = self.stream.alloc_zeros(hidden.len())?;
            unsafe {
                self.stream
                    .launch_builder(&self.ops.batch_norm)
                    .arg(&convolved)
                    .arg(&block.convolution.conv_weight)
                    .arg(&block.convolution.conv_bias)
                    .arg(mean)
                    .arg(variance)
                    .arg(&normalized)
                    .arg(&rows)
                    .arg(&self.conformer.hidden)
                    .arg(&1e-5f32)
                    .launch(flat(normalized.len()))?;
            }
            note_launch!();
            normalized
        } else {
            ensure!(
                block.convolution.running_mean.is_none() && block.convolution.running_var.is_none(),
                "layer-norm convolution has batch-norm statistics"
            );
            self.normalize_pair(
                &convolved,
                rows,
                &block.convolution.conv_weight,
                &block.convolution.conv_bias,
            )?
        };
        let activated = self.activate(&normalized, rows, self.conformer.hidden, 1)?;
        let delta = self.linear(&activated, rows, &block.convolution.pointwise2)?;
        self.residual(&mut hidden, &delta, 1.0)?;
        feed_forward(&mut hidden, &block.ff2, 0.5)?;
        let output = self.normalize(&hidden, rows, &block.output_norm)?;
        Ok(output)
    }

    /// Input and output are `[frames, 1024]` in native F32.
    pub fn layer(&self, index: usize, input: &[f32], mask: &[u8]) -> Result<Vec<f32>> {
        self.layer_right(index, input, mask, 0)
    }

    pub(crate) fn layer_right(
        &self,
        index: usize,
        input: &[f32],
        mask: &[u8],
        right_chunks: u32,
    ) -> Result<Vec<f32>> {
        let positions = self.stream.clone_htod(&self.positions(mask.len())?)?;
        let input = self.stream.clone_htod(input)?;
        let mask = self.upload_mask(mask)?;
        let output = self.layer_device(index, &input, &mask, &positions, right_chunks)?;
        Ok(self.stream.clone_dtoh(&output)?)
    }

    /// Input is `[frames, 128]`. Output is `[rows, 1024]`, its mask and valid row count.
    pub fn encode(&self, input: &[f32], valid: usize) -> Result<(Vec<f32>, Vec<u8>, usize)> {
        self.encode_right(input, valid, 0)
    }

    pub(crate) fn encode_right(
        &self,
        input: &[f32],
        valid: usize,
        right_chunks: u32,
    ) -> Result<(Vec<f32>, Vec<u8>, usize)> {
        let encoded = self.encode_device(input, valid, right_chunks)?;
        Ok((
            self.stream.clone_dtoh(&encoded.hidden)?,
            encoded.mask,
            encoded.valid,
        ))
    }

    fn upload_mask(&self, mask: &[u8]) -> Result<CudaSlice<u8>> {
        ensure!(
            !mask.is_empty() && mask.iter().all(|&v| v <= 1),
            "invalid encoder mask"
        );
        #[cfg(test)]
        let _range = super::profile::Range::new(true, c"speech.encoder.mask");
        Ok(self.stream.clone_htod(mask)?)
    }

    pub(in super::super) fn check_device_encoder(&self, hidden: &CudaSlice<f32>) -> Result<()> {
        // A dot product with zeros is zero for finite inputs and NaN for either infinity or NaN.
        let zeros = self.stream.alloc_zeros::<f32>(hidden.len())?;
        let mut sum = 0.0f32;
        unsafe {
            cublas_sys::cublasSdot_v2_64(
                *self.blas.handle(),
                i64::try_from(hidden.len())?,
                hidden.device_ptr(&self.stream).0 as *const f32,
                1,
                zeros.device_ptr(&self.stream).0 as *const f32,
                1,
                &mut sum,
            )
            .result()
            .context("encoder finite check")?;
        }
        ensure!(sum == 0.0, "non-finite encoder state");
        Ok(())
    }
    pub(in super::super) fn encode_device(
        &self,
        input: &[f32],
        valid: usize,
        right_chunks: u32,
    ) -> Result<EncodedRows> {
        #[cfg(test)]
        let _range = super::profile::Range::new(true, c"speech.encoder.offline");
        #[cfg(test)]
        {
            self.encode_calls.fetch_add(1, Ordering::Relaxed);
            ENCODE_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        self.check_right(right_chunks)?;
        let subsampled = self.subsample_device(input, valid)?;
        let positions = self
            .stream
            .clone_htod(&self.positions(subsampled.mask.len())?)?;
        let mask = self.upload_mask(&subsampled.mask)?;
        let mut hidden = subsampled.hidden;
        for index in 0..self.blocks.len() {
            hidden = self.layer_device(index, &hidden, &mask, &positions, right_chunks)?;
        }
        Ok(EncodedRows {
            hidden,
            mask: subsampled.mask,
            valid: subsampled.valid,
        })
    }

    #[cfg(test)]
    pub(crate) fn encode_calls(&self) -> u64 {
        self.encode_calls.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn reset_encode_calls(&self) {
        self.encode_calls.store(0, Ordering::Relaxed);
    }

    pub(super) fn attend(&self, launch: AttentionLaunch<'_>) -> Result<()> {
        let hidden = self.conformer.hidden as usize;
        let rows = launch.rows as usize;
        let key_rows = launch.key_rows as usize;
        let lanes = launch.lanes as usize;
        self.check_right(launch.right_chunks)?;
        ensure!(
            lanes >= 1
                && key_rows >= rows
                && launch.k.len() == lanes * key_rows * hidden
                && launch.v.len() == lanes * key_rows * hidden
                && launch.q.len() == lanes * rows * hidden
                && launch.output.len() == lanes * rows * hidden
                && launch.relative.len() >= lanes * (rows + key_rows - 1) * hidden
                && launch.mask.len() >= key_rows
                && launch.valid_keys <= key_rows as u32
                && (self.conformer.chunk_size != 0
                    || (launch.query_offset == 0
                        && launch.kv_offset == 0
                        && launch.key_rows == launch.rows)),
            "attention launch shape rows={rows} key_rows={key_rows} lanes={lanes}"
        );
        unsafe {
            self.stream
                .launch_builder(&self.ops.relative_attention)
                .arg(&launch.q)
                .arg(launch.k)
                .arg(launch.v)
                .arg(launch.relative)
                .arg(launch.bias_u)
                .arg(launch.bias_v)
                .arg(launch.mask)
                .arg(launch.output)
                .arg(&launch.rows)
                .arg(&self.conformer.heads)
                .arg(&(self.conformer.hidden / self.conformer.heads))
                .arg(&{
                    let head_dim = (self.conformer.hidden / self.conformer.heads) as f32;
                    1.0f32 / head_dim.sqrt()
                })
                .arg(&self.conformer.chunk_size)
                .arg(&self.conformer.left_chunks)
                .arg(&launch.right_chunks)
                .arg(&launch.key_rows)
                .arg(&launch.query_offset)
                .arg(&launch.kv_offset)
                .arg(&launch.valid_keys)
                .arg(&launch.lanes)
                .arg(&launch.left_slide)
                .launch(LaunchConfig {
                    grid_dim: (launch.rows, self.conformer.heads, launch.lanes),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: (8 + launch.key_rows) * 4,
                })?;
        }
        note_launch!();
        #[cfg(test)]
        ATTENTION_QUERY_ROWS.store(u64::from(launch.rows), std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    pub(super) fn copy_device(
        &self,
        source: &CudaSlice<f32>,
        source_at: usize,
        dest: &mut CudaSlice<f32>,
        dest_at: usize,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        ensure!(
            source_at
                .checked_add(count)
                .is_some_and(|end| end <= source.len())
                && dest_at
                    .checked_add(count)
                    .is_some_and(|end| end <= dest.len()),
            "device copy exceeds allocation"
        );
        self.stream.memcpy_dtod(
            &source.slice(source_at..source_at + count),
            &mut dest.slice_mut(dest_at..dest_at + count),
        )?;
        Ok(())
    }

    pub(super) fn time_prepend(
        &self,
        input: &CudaSlice<f32>,
        frequency: usize,
        channels: usize,
        cache: Option<&CudaSlice<f32>>,
        zero_frames: usize,
    ) -> Result<CudaSlice<f32>> {
        let frame = frequency * channels;
        let extra = if let Some(cache) = cache {
            ensure!(
                cache.len() == frame && zero_frames == 0,
                "streaming conv prepend frame {frame}"
            );
            1
        } else {
            ensure!(zero_frames > 0, "streaming conv prepend is empty");
            zero_frames
        };
        let mut output = self.stream.alloc_zeros(input.len() + extra * frame)?;
        if let Some(cache) = cache {
            self.copy_device(cache, 0, &mut output, 0, frame)?;
        }
        self.copy_device(input, 0, &mut output, extra * frame, input.len())?;
        Ok(output)
    }

    pub(super) fn prepare_position_slots(
        &self,
        key_rows: &[u32],
        stream_bytes: usize,
    ) -> Result<()> {
        if self.position_slots.get().is_some() {
            return Ok(());
        }
        let (free, total) = self.stream.context().mem_get_info()?;
        let available = free
            .saturating_sub(crate::prefill::device_reserve(total))
            .saturating_sub(stream_bytes);
        self.position_slots.get_or_init(|| {
            PositionSlot::within_budget(
                key_rows,
                self.conformer.hidden as usize,
                self.blocks.len(),
                available,
            )
        });
        Ok(())
    }

    pub(super) fn project_position(
        &self,
        raw: &CudaSlice<f32>,
        layer: usize,
        key_rows: u32,
    ) -> Result<CudaSlice<f32>> {
        #[cfg(test)]
        let _range = super::profile::Range::new(true, c"speech.position.project");
        self.linear(
            raw,
            2 * key_rows - 1,
            &self
                .blocks
                .get(layer)
                .context("position layer outside encoder")?
                .attention
                .relative,
        )
    }

    pub(super) fn position_rows<'a>(
        &self,
        key_rows: u32,
        raw: impl FnOnce() -> Result<Cow<'a, CudaSlice<f32>>>,
    ) -> Result<PositionRows<'a>> {
        let slots = self
            .position_slots
            .get()
            .context("streaming position cache was not sized")?;
        let Some(slot) = slots.iter().find(|s| s.key_rows == key_rows) else {
            return Ok(PositionRows::Raw(raw()?));
        };
        let mut entry = slot
            .layers
            .lock()
            .map_err(|_| anyhow::anyhow!("position projection cache poisoned"))?;
        if let Some(layers) = entry.as_ref() {
            return Ok(PositionRows::Projected(Arc::clone(layers)));
        }
        let table = raw()?;
        let layers = (0..self.blocks.len())
            .map(|i| self.project_position(&table, i, key_rows))
            .collect::<Result<Vec<_>>>()?;
        let layers = Arc::<[CudaSlice<f32>]>::from(layers);
        *entry = Some(Arc::clone(&layers));
        Ok(PositionRows::Projected(layers))
    }
}
