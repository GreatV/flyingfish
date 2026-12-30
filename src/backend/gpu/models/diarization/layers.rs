use super::{CacheUpdate, Diarization, EncoderEpilogue, Linear, Norm, matrix};
use crate::backend::gpu::PushKernelArg;
use crate::backend::gpu::contracts::{Tensor, TensorMut, no_overlap, view};
use crate::backend::gpu::ops::attention::flash::F32Mask;
use crate::backend::gpu::ops::blas;
use crate::backend::gpu::ops::common as ops;
use anyhow::{Context, Result, ensure};

impl Diarization {
    fn project(
        &self,
        input: Tensor<f32, 2>,
        weight: &Linear,
        destination: Tensor<f32, 2>,
    ) -> Result<()> {
        let w = matrix(
            &weight.weight,
            &self.stream,
            weight.shape[0],
            weight.shape[1],
        )?;
        blas::linear_f32_on(&self.blas, w, input, &mut TensorMut(destination))
    }

    fn apply_linear(
        &self,
        input: Tensor<f32, 2>,
        weight: &Linear,
        destination: Tensor<f32, 2>,
    ) -> Result<()> {
        self.project(input, weight, destination)?;
        if let Some(bias) = &weight.bias {
            unsafe {
                self.stream
                    .launch_builder(&self.kernels.bias)
                    .arg(&destination.ptr)
                    .arg(bias)
                    .arg(&destination.ptr)
                    .arg(&destination.shape[0])
                    .arg(&destination.shape[1])
                    .launch(ops::flat(
                        (destination.shape[0] as usize) * (destination.shape[1] as usize),
                    ))?;
            }
        }
        Ok(())
    }

    fn normalize(
        &self,
        input: Tensor<f32, 2>,
        weight: &Norm,
        output: Tensor<f32, 2>,
    ) -> Result<()> {
        ensure!(
            input.shape == output.shape,
            "diarization normalization extent"
        );
        let [rows, width] = input.shape;
        unsafe {
            self.stream
                .launch_builder(&self.kernels.norm)
                .arg(&input.ptr)
                .arg(&weight.weight)
                .arg(&weight.bias)
                .arg(&output.ptr)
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
                .launch(ops::grid(rows as usize, 256))?;
        }
        Ok(())
    }

    fn encoder_projection(
        &self,
        input: Tensor<f32, 2>,
        weight: &Linear,
        destination: Tensor<f32, 2>,
        epilogue: EncoderEpilogue,
    ) -> Result<()> {
        let [rows, width] = destination.shape;
        let count = u64::from(rows) * u64::from(width);
        let bias = weight
            .bias
            .as_ref()
            .context("missing encoder projection bias")?;
        ensure!(
            destination.stride == [u64::from(width), 1] && bias.len() == width as usize,
            "diarization projection epilogue layout"
        );
        if matches!(epilogue, EncoderEpilogue::Gelu) {
            u32::try_from(count).context("diarization bias GELU extent overflow")?;
        }
        if let EncoderEpilogue::Residual(residual) = epilogue {
            ensure!(
                residual.shape == destination.shape && residual.stride == destination.stride,
                "diarization residual layout"
            );
            no_overlap(&residual, &destination, "residual", "projection")?;
        }
        self.project(input, weight, destination)?;
        unsafe {
            match epilogue {
                EncoderEpilogue::Gelu => {
                    self.stream
                        .launch_builder(&self.kernels.bias_gelu)
                        .arg(&destination.ptr)
                        .arg(bias)
                        .arg(&destination.ptr)
                        .arg(&rows)
                        .arg(&width)
                        .launch(ops::flat(count as usize))?;
                }
                EncoderEpilogue::Residual(residual) => {
                    self.stream
                        .launch_builder(&self.kernels.bias_residual)
                        .arg(&destination.ptr)
                        .arg(bias)
                        .arg(&residual.ptr)
                        .arg(&count)
                        .arg(&width)
                        .arg(&1u64)
                        .launch(ops::flat(count as usize))?;
                }
            }
        }
        Ok(())
    }

    fn relu(&self, values: Tensor<f32, 2>) -> Result<()> {
        let [rows, width] = values.shape;
        unsafe {
            self.stream
                .launch_builder(&self.kernels.relu)
                .arg(&values.ptr)
                .arg(&values.ptr)
                .arg(&rows)
                .arg(&width)
                .arg(&0i32)
                .launch(ops::flat(rows as usize * width as usize))?;
        }
        Ok(())
    }

    fn rotary(&self, values: Tensor<f32, 2>) -> Result<()> {
        let rows = values.shape[0];
        let dim = self.spec.hidden / self.spec.heads;
        unsafe {
            self.stream
                .launch_builder(&self.kernels.rotary)
                .arg(&values.ptr)
                .arg(&self.cos)
                .arg(&self.sin)
                .arg(&(rows as i32))
                .arg(&(self.spec.heads as i32))
                .arg(&(dim as i32))
                .arg(&(dim as i32))
                .launch(ops::flat((rows as usize) * (self.spec.hidden as usize) / 2))?;
        }
        Ok(())
    }

    pub(super) fn pool_probs(&self, rows: u32, mask: &[bool]) -> Result<Vec<f32>> {
        let width = self.spec.speakers;
        ensure!(
            mask.len() == rows as usize,
            "diarization probability mask extent"
        );
        unsafe {
            self.stream
                .launch_builder(&self.kernels.pool)
                .arg(&self.workspace.logits)
                .arg(&self.workspace.probs)
                .arg(&rows)
                .arg(&width)
                .launch(ops::flat((rows as usize) * (width as usize)))?;
        }
        let count = (rows as usize) * (width as usize);
        let mut probs = self
            .stream
            .clone_dtoh(&self.workspace.probs.slice(..count))?;
        for (row, valid) in mask.iter().enumerate().take(rows as usize) {
            if !valid {
                let begin = row * width as usize;
                probs[begin..begin + width as usize].fill(0.0);
            }
        }
        Ok(probs)
    }

    pub(super) fn grow_input_capacity(&mut self, rows: usize) -> Result<()> {
        let hidden = self.spec.hidden as usize;
        let width = self.spec.factor as usize * self.spec.mel.mel_bins as usize;
        let current =
            (self.workspace.input_embeds.len() / hidden).min(self.workspace.features.len() / width);
        if rows <= current {
            return Ok(());
        }
        let feature_count = rows
            .checked_mul(width)
            .context("diarization input feature count overflow")?;
        let embed_count = rows
            .checked_mul(hidden)
            .context("diarization input embedding count overflow")?;
        let bytes = feature_count
            .checked_add(embed_count)
            .and_then(|count| count.checked_mul(std::mem::size_of::<f32>()))
            .context("diarization input buffer bytes overflow")?;
        let available = self
            .device
            .workspace_budget(self.initial_free, self.initial_used, self.device_budget, 0)
            .context("diarization input buffer budget")?;
        ensure!(
            bytes <= available,
            "diarization input buffers need {bytes} bytes; device budget {available} bytes"
        );
        self.workspace.features = self.stream.alloc_zeros(feature_count)?;
        self.workspace.input_embeds = self.stream.alloc_zeros(embed_count)?;
        Ok(())
    }

    pub(super) fn embed_features(
        &mut self,
        features: &[f32],
        rows: u32,
        offset: usize,
    ) -> Result<()> {
        let mel_bins = self.spec.mel.mel_bins as usize;
        let width = (self.spec.factor as usize) * mel_bins;
        let count = (rows as usize) * width;
        let hidden = self.spec.hidden as usize;
        ensure!(features.len() == count, "diarization feature extent");
        ensure!(
            offset + (rows as usize) * hidden <= self.workspace.embeds.len(),
            "diarization embedding extent"
        );
        self.stream
            .memcpy_htod(features, &mut self.workspace.features.slice_mut(..count))?;
        let input = view(
            &self.workspace.features,
            &self.stream,
            0,
            [rows, width as u32],
            [width as u64, 1],
        )?;
        let destination = view(
            &self.workspace.embeds,
            &self.stream,
            offset,
            [rows, self.spec.hidden],
            [u64::from(self.spec.hidden), 1],
        )?;
        self.apply_linear(input, &self.embedding, destination)?;
        self.calls[0] += 1;
        Ok(())
    }

    pub(super) fn embed_all_features(&mut self, features: &[f32], rows: u32) -> Result<()> {
        let mel_bins = self.spec.mel.mel_bins as usize;
        let width = (self.spec.factor as usize) * mel_bins;
        let hidden = self.spec.hidden as usize;
        let total_rows = rows as usize;
        let count = total_rows * width;
        ensure!(features.len() == count, "diarization feature extent");
        ensure!(
            total_rows * hidden <= self.workspace.input_embeds.len(),
            "diarization input embedding extent"
        );
        if rows == 0 {
            self.calls[0] += 1;
            return Ok(());
        }
        self.stream
            .memcpy_htod(features, &mut self.workspace.features.slice_mut(..count))?;
        let tile_rows = (self.spec.offline.frames + self.spec.offline.right) as usize;
        for tile_start in (0..total_rows).step_by(tile_rows) {
            let tile = tile_rows.min(total_rows - tile_start);
            let tile_u32 = u32::try_from(tile)?;
            let input = view(
                &self.workspace.features,
                &self.stream,
                tile_start * width,
                [tile_u32, width as u32],
                [width as u64, 1],
            )?;
            let destination = view(
                &self.workspace.input_embeds,
                &self.stream,
                tile_start * hidden,
                [tile_u32, self.spec.hidden],
                [u64::from(self.spec.hidden), 1],
            )?;
            self.apply_linear(input, &self.embedding, destination)?;
        }
        self.calls[0] += 1;
        Ok(())
    }

    pub(super) fn run_embeddings(
        &mut self,
        rows: u32,
        valid: u32,
        mask: &[bool],
        emitted_frames: std::ops::Range<usize>,
        update: Option<(usize, u32)>,
    ) -> Result<(Vec<f32>, Option<CacheUpdate>)> {
        self.calls[1] += 1;
        self.encode(rows, valid)?;
        self.classify(rows)?;
        let speakers = self.spec.speakers as usize;
        ensure!(
            emitted_frames.start <= emitted_frames.end
                && emitted_frames.end <= rows as usize * self.spec.factor as usize,
            "diarization emitted frame extent"
        );
        let logits = self.stream.clone_dtoh(
            &self
                .workspace
                .logits
                .slice(emitted_frames.start * speakers..emitted_frames.end * speakers),
        )?;
        let update = match update {
            Some((state, chunk)) => self.update_state(state, rows, chunk, mask)?,
            None => None,
        };
        Ok((logits, update))
    }

    fn encode(&self, rows: u32, valid: u32) -> Result<()> {
        let h = self.spec.hidden;
        let hidden = matrix(&self.workspace.hidden, &self.stream, rows, h)?;
        let normalized = matrix(&self.workspace.normalized, &self.stream, rows, h)?;
        self.normalize(
            matrix(&self.workspace.embeds, &self.stream, rows, h)?,
            &self.input_norm,
            hidden,
        )?;
        for layer in &self.layers {
            self.normalize(hidden, &layer.norm1, normalized)?;
            for (weight, values) in layer.qkv.iter().zip(&self.workspace.qkv) {
                self.apply_linear(normalized, weight, matrix(values, &self.stream, rows, h)?)?;
            }
            self.rotary(matrix(&self.workspace.qkv[0], &self.stream, rows, h)?)?;
            self.rotary(matrix(&self.workspace.qkv[1], &self.stream, rows, h)?)?;
            let heads = self.spec.heads;
            let dim = h / heads;
            let head_view = |buffer| {
                view(
                    buffer,
                    &self.stream,
                    0,
                    [heads, rows, dim],
                    [u64::from(dim), u64::from(h), 1],
                )
            };
            self.attention.run_cublas(
                &self.blas,
                head_view(&self.workspace.qkv[0])?,
                head_view(&self.workspace.qkv[1])?,
                head_view(&self.workspace.qkv[2])?,
                &mut TensorMut(head_view(&self.workspace.attention)?),
                F32Mask {
                    causal: false,
                    valid_keys: valid,
                    query_base: 0,
                    window: 0,
                },
            )?;
            let delta = matrix(&self.workspace.delta, &self.stream, rows, h)?;
            self.encoder_projection(
                matrix(&self.workspace.attention, &self.stream, rows, h)?,
                &layer.output,
                delta,
                EncoderEpilogue::Residual(hidden),
            )?;
            self.normalize(delta, &layer.norm2, normalized)?;
            let up = matrix(
                &self.workspace.up,
                &self.stream,
                rows,
                self.spec.intermediate,
            )?;
            self.encoder_projection(normalized, &layer.up, up, EncoderEpilogue::Gelu)?;
            self.encoder_projection(up, &layer.down, hidden, EncoderEpilogue::Residual(delta))?;
        }
        self.normalize(hidden, &self.final_norm, normalized)
    }

    fn classify(&self, rows: u32) -> Result<()> {
        let c = self.spec.head_hidden;
        let projected = matrix(&self.workspace.projection, &self.stream, rows, c)?;
        self.apply_linear(
            matrix(
                &self.workspace.normalized,
                &self.stream,
                rows,
                self.spec.hidden,
            )?,
            &self.projection,
            projected,
        )?;
        unsafe {
            self.stream
                .launch_builder(&self.kernels.pad)
                .arg(&projected.ptr)
                .arg(&self.workspace.padded)
                .arg(&i64::from(rows))
                .arg(&1i64)
                .arg(&i64::from(c))
                .launch(ops::flat(((rows + 2) * c) as usize))?;
            self.stream
                .launch_builder(&self.kernels.im2col)
                .arg(&self.workspace.padded)
                .arg(&self.workspace.columns)
                .arg(&i64::from(rows))
                .arg(&(c as i32))
                .arg(&3i32)
                .arg(&1i32)
                .arg(&1i32)
                .launch(ops::flat((rows * c * 3) as usize))?;
        }
        self.apply_linear(
            matrix(&self.workspace.columns, &self.stream, rows, c * 3)?,
            &self.convolution,
            matrix(
                &self.workspace.subpixel,
                &self.stream,
                rows,
                c * self.spec.factor,
            )?,
        )?;
        let output_rows = rows * self.spec.factor;
        let subpixel = matrix(&self.workspace.subpixel, &self.stream, output_rows, c)?;
        self.relu(subpixel)?;
        let classified = matrix(&self.workspace.classifier, &self.stream, output_rows, c)?;
        self.apply_linear(subpixel, &self.dense, classified)?;
        self.relu(classified)?;
        self.apply_linear(
            classified,
            &self.output,
            matrix(
                &self.workspace.logits,
                &self.stream,
                output_rows,
                self.spec.speakers,
            )?,
        )
    }
}
