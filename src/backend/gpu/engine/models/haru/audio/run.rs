use super::ops::Site;
use super::{Batch, HaruAudio, PROJECTOR_EPS, Projector, SCALARS, at};
use crate::backend::gpu::ops::common::{RmsMode, RmsOptions, flat};
use crate::backend::gpu::{DevicePtr, PushKernelArg};
use crate::models::haru::SCALAR_FEATURES;
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, CudaView};
use half::bf16;

impl HaruAudio {
    fn site(&mut self, rows: usize) -> Result<Site<'_>> {
        let meta = self
            .metas
            .get(&rows)
            .with_context(|| format!("the norms' metadata of {rows} rows is not bound"))?
            .device_ptr(&self.stream)
            .0;
        Ok(Site {
            stream: &self.stream,
            common: &self.common,
            ops: &self.ops,
            unscale_kernel: &self.unscale_kernel,
            features_kernel: &self.features_kernel,
            silu_kernel: &self.silu_kernel,
            silu_mul_kernel: &self.silu_mul_kernel,
            modulate_kernel: &self.modulate_kernel,
            gated_add_kernel: &self.gated_add_kernel,
            blas: &self.blas,
            weights: &self.weights,
            pairs: &self.pairs,
            freqs: &self.freqs,
            ones: &self.ones,
            rows,
            meta,
            widest: self.widest,
            index: &self.index,
            scratch: &mut self.scratch,
            #[cfg(test)]
            taping: self.taping,
            #[cfg(test)]
            taped: 0,
            #[cfg(test)]
            tape: &mut self.tape,
        })
    }

    /// The four scalars' values of each row, as the head reads them: the time 0, the interval,
    /// 1, and `1 - 1 / guidance` of the row. A scalar's values of every row stand beside each
    /// other, the scalars in order.
    pub(in crate::backend::gpu) fn set_guidance(&mut self, guidance: &[f32]) -> Result<()> {
        ensure!(
            guidance.len() == self.rows,
            "the head takes a guidance a row of {} rows, not {}",
            self.rows,
            guidance.len()
        );
        ensure!(
            guidance
                .iter()
                .all(|value| value.is_finite() && *value > 0.0),
            "a head guidance is finite and above zero"
        );
        let values: Vec<bf16> = std::iter::repeat_n(bf16::from_f32(0.0), self.rows)
            .chain(std::iter::repeat_n(
                bf16::from_f32(self.interval_embed),
                self.rows,
            ))
            .chain(std::iter::repeat_n(bf16::from_f32(1.0), self.rows))
            .chain(
                guidance
                    .iter()
                    .map(|value| bf16::from_f32(1.0 - 1.0 / value)),
            )
            .collect();
        Ok(self.stream.memcpy_htod(&values, &mut self.scratch.values)?)
    }

    /// The head's input rows: the last step's final rows of the norm.
    pub(in crate::backend::gpu) fn set_hidden(&mut self, norm: &CudaView<'_, bf16>) -> Result<()> {
        ensure!(
            norm.len() == self.rows * self.hidden,
            "the head takes {} hidden values of {} rows, not {}",
            self.rows * self.hidden,
            self.rows,
            norm.len()
        );
        Ok(self
            .stream
            .memcpy_dtod(norm, &mut self.scratch.hidden_a.slice_mut(..norm.len()))?)
    }

    /// The head's noise going in: the slot a draw writes.
    pub(in crate::backend::gpu) fn noise_slot(&mut self) -> &mut CudaSlice<bf16> {
        &mut self.scratch.sample
    }

    /// The head's input rows: the decision reads them for the PAD and EOP cells.
    pub(in crate::backend::gpu) fn hidden_slot(&self) -> &CudaSlice<bf16> {
        &self.scratch.hidden_a
    }

    /// `scale_latents` of both streams' latents at `source`, in F32 with one rounding: `widest`
    /// rows a stream, the model's and then the user's, into `scaled`. A prefill span's latents.
    pub(in crate::backend::gpu) fn scale_span(&mut self, source: u64) -> Result<()> {
        let (bias, scale, latent, widest) = (
            self.latent_bias,
            self.latent_scale,
            self.latent_dim,
            self.widest,
        );
        let count = 2 * widest * latent;
        let target = at(&self.scratch.scaled, &self.stream, 0);
        unsafe {
            self.stream
                .launch_builder(&self.scale_half_kernel)
                .arg(&source)
                .arg(&bias)
                .arg(&scale)
                .arg(&target)
                .arg(&i64::try_from(count)?)
                .launch(flat(count))?;
        }
        Ok(())
    }

    /// `scale_latents` of `rows` latents at `source` into the block of `block`'s stream, in F32
    /// with one rounding: `source` is BF16, or F32 when `float` is set.
    fn scale(&mut self, rows: usize, source: u64, block: usize, float: bool) -> Result<()> {
        let widest = self.widest;
        ensure!(
            rows > 0 && rows <= widest && block < 2,
            "a stream takes 1 to {widest} rows of the model's or the user's block, not {rows} of block {block}"
        );
        let (bias, scale, latent) = (self.latent_bias, self.latent_scale, self.latent_dim);
        let target = at(&self.scratch.scaled, &self.stream, block * widest * latent);
        let kernel = if float {
            &self.scale_kernel
        } else {
            &self.scale_half_kernel
        };
        unsafe {
            self.stream
                .launch_builder(kernel)
                .arg(&source)
                .arg(&bias)
                .arg(&scale)
                .arg(&target)
                .arg(&i64::try_from(rows * latent)?)
                .launch(flat(rows * latent))?;
        }
        Ok(())
    }

    /// `scale_latents` of `rows` F32 latents at `source`: the publisher's model stream of a frame.
    pub(in crate::backend::gpu) fn scale_f32(
        &mut self,
        rows: usize,
        source: u64,
        block: usize,
    ) -> Result<()> {
        self.scale(rows, source, block, true)
    }

    /// `scale_latents` of `rows` BF16 latents at `source`: the publisher's user stream.
    pub(in crate::backend::gpu) fn scale_half(
        &mut self,
        rows: usize,
        source: u64,
        block: usize,
    ) -> Result<()> {
        self.scale(rows, source, block, false)
    }

    /// The two streams' masks of `rows` rows, a value a row: the model's, then the user's.
    pub(in crate::backend::gpu) fn set_masks(
        &mut self,
        model: &[i32],
        user: &[i32],
        rows: usize,
    ) -> Result<()> {
        let widest = self.widest;
        ensure!(
            model.len() == rows && user.len() == rows && rows <= widest,
            "the masks hold {} and {} values, not the {rows} rows of {widest}",
            model.len(),
            user.len()
        );
        self.stream
            .memcpy_htod(model, &mut self.masks.slice_mut(..rows))?;
        Ok(self
            .stream
            .memcpy_htod(user, &mut self.masks.slice_mut(widest..widest + rows))?)
    }

    /// `y = bf16(y * m)` over `[rows, width]` in place: the mask of `block`'s stream, 0 or 1 a
    /// row.
    pub(in crate::backend::gpu) fn mask(
        &mut self,
        y: u64,
        rows: usize,
        width: usize,
        block: usize,
    ) -> Result<()> {
        let first = block * self.widest;
        unsafe {
            self.stream
                .launch_builder(&self.mask_kernel)
                .arg(&y)
                .arg(&self.masks.slice(first..first + rows))
                .arg(&i64::try_from(rows)?)
                .arg(&i32::try_from(width)?)
                .launch(flat(rows * width))?;
        }
        Ok(())
    }

    /// Both projectors over the `rows` rows of `scaled`: `fc1`, the norm and `fc2`, the model's
    /// block and then the user's, into the two blocks of `out`, `widest` rows of `hidden` apart.
    pub(in crate::backend::gpu) fn project(&mut self, rows: usize, out: u64) -> Result<()> {
        let (hidden, latent, widest) = (self.hidden, self.latent_dim, self.widest);
        let site = self.site(rows)?;
        let stream = site.stream;
        let first = |slot: &CudaSlice<bf16>| at(slot, stream, 0);
        let block = |slot: &CudaSlice<bf16>, columns: usize| Batch {
            pointer: first(slot),
            rows,
            stride: (widest * columns) as u64,
            span: 2 * widest * columns,
        };
        site.gemm_projectors(
            &site.pairs.projector_fc1,
            &site.pairs.projector_fc1_bias,
            (hidden, latent),
            block(&site.scratch.scaled, latent),
            block(&site.scratch.hidden_a, hidden),
        )?;
        for projector in [Projector::Model, Projector::User] {
            let skip = projector.block() * widest * hidden;
            site.rms(
                at(&site.scratch.hidden_a, stream, skip),
                site.weight(&format!("{}.norm.weight", projector.name()))?,
                at(&site.scratch.hidden_b, stream, skip),
                hidden,
                RmsOptions {
                    mode: RmsMode::Unrounded,
                    eps: PROJECTOR_EPS,
                },
            )?;
        }
        site.gemm_projectors(
            &site.pairs.projector_fc2,
            &site.pairs.projector_fc2_bias,
            (hidden, hidden),
            block(&site.scratch.hidden_b, hidden),
            Batch {
                pointer: out,
                rows,
                stride: (widest * hidden) as u64,
                span: 2 * widest * hidden,
            },
        )
    }

    /// The head's last sample, in `sample_values`, unscaled in F32 into `unscaled_values`: the
    /// publisher's `x / latent_scale - latent_bias`.
    pub(in crate::backend::gpu) fn unscale_sample(&mut self) -> Result<()> {
        let (rows, latent, scale, bias) = (
            self.rows,
            self.latent_dim,
            self.latent_scale,
            self.latent_bias,
        );
        let site = self.site(rows)?;
        let stream = site.stream;
        let unscaled = site.scratch.unscaled.device_ptr(stream).0;
        site.unscale(
            at(&site.scratch.sample, stream, 0),
            unscaled,
            scale,
            bias,
            rows * latent,
        )
    }

    /// The last unscaled sample: the head's rows of `latent` F32 values.
    pub(in crate::backend::gpu) fn unscaled_values(&self) -> &CudaSlice<f32> {
        &self.scratch.unscaled
    }

    /// The head's last sample: the head's rows of `latent` values.
    #[cfg(test)]
    pub(crate) fn sample_values(&self) -> &CudaSlice<bf16> {
        &self.scratch.sample
    }

    /// A gate's force: the model's latents of the next position are `values`.
    #[cfg(test)]
    pub(crate) fn set_unscaled(&mut self, values: &[f32]) -> Result<()> {
        ensure!(
            values.len() == self.rows * self.latent_dim,
            "the unscaled latents take {} values of {} rows, not {}",
            self.latent_dim,
            self.rows,
            values.len()
        );
        Ok(self
            .stream
            .memcpy_htod(values, &mut self.scratch.unscaled)?)
    }

    /// The head over the rows its slots hold; the sample stays in its slot. The four scalar
    /// embeddings are one strided batch, their sums follow in the publisher's order; a layer's
    /// gate and up projections are one GEMM over their stacked weight.
    pub(in crate::backend::gpu) fn head(&mut self) -> Result<()> {
        let (rows, width, ffn, latent) = (self.rows, self.hidden, self.ffn, self.latent_dim);
        let (eps, layers) = (self.eps, self.layers);
        let scalars = SCALARS.len();
        #[cfg(test)]
        let mut site = self.site(rows)?;
        #[cfg(not(test))]
        let site = self.site(rows)?;
        let stream = site.stream;
        let first = |slot: &CudaSlice<bf16>| at(slot, stream, 0);
        let batch = |slot: &CudaSlice<bf16>, columns: usize| Batch {
            pointer: first(slot),
            rows,
            stride: (rows * columns) as u64,
            span: scalars * rows * columns,
        };
        site.gemm(
            site.weight("head.cond_proj.weight")?,
            (rows, width, width),
            first(&site.scratch.hidden_a),
            first(&site.scratch.cond),
        )?;
        #[cfg(test)]
        site.tap(|scratch| &scratch.cond, rows * width)?;
        site.features(
            first(&site.scratch.values),
            first(&site.scratch.features),
            scalars * rows,
        )?;
        site.gemm_batched(
            &site.pairs.scalar_fc1,
            (scalars, width, SCALAR_FEATURES),
            batch(&site.scratch.features, SCALAR_FEATURES),
            batch(&site.scratch.embed_first, width),
        )?;
        site.silu(first(&site.scratch.embed_first), scalars * rows * width)?;
        site.gemm_batched(
            &site.pairs.scalar_fc2,
            (scalars, width, width),
            batch(&site.scratch.embed_first, width),
            batch(&site.scratch.embed, width),
        )?;
        #[cfg(test)]
        site.tap(|scratch| &scratch.embed, scalars * rows * width)?;
        let cond = first(&site.scratch.cond);
        for scalar in 0..scalars {
            site.add(
                cond,
                at(&site.scratch.embed, stream, scalar * rows * width),
                rows * width,
            )?;
        }
        site.silu(cond, rows * width)?;
        site.gemm(
            site.weight("head.latent_proj.weight")?,
            (rows, width, latent),
            first(&site.scratch.sample),
            first(&site.scratch.x),
        )?;
        for layer in 0..layers {
            let name = format!("head.layers.{layer}");
            site.gemm(
                site.weight(&format!("{name}.ada.weight"))?,
                (rows, 3 * width, width),
                cond,
                first(&site.scratch.ada),
            )?;
            #[cfg(test)]
            site.tap(|scratch| &scratch.ada, rows * 3 * width)?;
            site.rms(
                first(&site.scratch.x),
                site.weight(&format!("{name}.norm.weight"))?,
                first(&site.scratch.normed),
                width,
                RmsOptions {
                    mode: RmsMode::Standard,
                    eps,
                },
            )?;
            let ada = first(&site.scratch.ada);
            site.modulate(
                first(&site.scratch.normed),
                (ada, ada + (width * size_of::<bf16>()) as u64),
                first(&site.scratch.modulated),
                (width, 3 * width),
            )?;
            #[cfg(test)]
            site.tap(|scratch| &scratch.modulated, rows * width)?;
            site.gemm(
                &site.pairs.gate_up[layer],
                (rows, 2 * ffn, width),
                first(&site.scratch.modulated),
                first(&site.scratch.gate_up),
            )?;
            for row in 0..rows {
                let stacked = at(&site.scratch.gate_up, stream, row * 2 * ffn);
                site.silu_mul(
                    stacked,
                    stacked + (ffn * size_of::<bf16>()) as u64,
                    at(&site.scratch.act, stream, row * ffn),
                    ffn,
                )?;
            }
            site.gemm(
                site.weight(&format!("{name}.ffn.down_proj.weight"))?,
                (rows, width, ffn),
                first(&site.scratch.act),
                first(&site.scratch.ffn),
            )?;
            #[cfg(test)]
            site.tap(|scratch| &scratch.ffn, rows * width)?;
            site.gated_add(
                first(&site.scratch.x),
                first(&site.scratch.ffn),
                ada + (2 * width * size_of::<bf16>()) as u64,
                (width, 3 * width),
            )?;
            #[cfg(test)]
            site.tap(|scratch| &scratch.x, rows * width)?;
        }
        site.gemm(
            site.weight("head.final.ada.weight")?,
            (rows, 2 * width, width),
            cond,
            first(&site.scratch.ada),
        )?;
        #[cfg(test)]
        site.tap(|scratch| &scratch.ada, rows * 2 * width)?;
        site.rms(
            first(&site.scratch.x),
            site.ones,
            first(&site.scratch.normed),
            width,
            RmsOptions {
                mode: RmsMode::Standard,
                eps,
            },
        )?;
        let ada = first(&site.scratch.ada);
        site.modulate(
            first(&site.scratch.normed),
            (ada, ada + (width * size_of::<bf16>()) as u64),
            first(&site.scratch.modulated),
            (width, 2 * width),
        )?;
        #[cfg(test)]
        site.tap(|scratch| &scratch.modulated, rows * width)?;
        site.gemm(
            site.weight("head.final.proj.weight")?,
            (rows, latent, width),
            first(&site.scratch.modulated),
            first(&site.scratch.velocity),
        )?;
        #[cfg(test)]
        site.tap(|scratch| &scratch.velocity, rows * latent)?;
        // One step of the interval 1: `z = z + velocity`.
        site.add(
            first(&site.scratch.sample),
            first(&site.scratch.velocity),
            rows * latent,
        )?;
        #[cfg(test)]
        site.tap(|scratch| &scratch.sample, rows * latent)?;
        Ok(())
    }

    /// The head's taps of the last call, in the publisher's order: the condition, the four
    /// scalar embeddings, a layer's ada, modulated rows, FFN output and output, the final ada,
    /// its modulated rows, the velocity and the sample.
    #[cfg(test)]
    pub(crate) fn tape(&mut self) -> Result<Vec<Vec<bf16>>> {
        let (rows, width, latent) = (self.rows, self.hidden, self.latent_dim);
        let mut lengths = vec![rows * width];
        lengths.extend(std::iter::repeat_n(rows * width, SCALARS.len()));
        for _ in 0..self.layers {
            lengths.extend([rows * 3 * width, rows * width, rows * width, rows * width]);
        }
        lengths.extend([rows * 2 * width, rows * width, rows * latent, rows * latent]);
        let values = self.stream.clone_dtoh(&self.tape)?;
        ensure!(
            values.len() == lengths.iter().sum::<usize>(),
            "the tape holds {} values, not the head's {}",
            values.len(),
            lengths.iter().sum::<usize>()
        );
        let mut first = 0;
        Ok(lengths
            .into_iter()
            .map(|length| {
                let next = values[first..first + length].to_vec();
                first += length;
                next
            })
            .collect())
    }

    /// A gate's switch: the head's taps go to the tape.
    #[cfg(test)]
    pub(crate) fn tape_on(&mut self) {
        self.taping = true;
    }

    /// One projector over raw latents `[rows, latent]`, `rows` the largest count the projectors
    /// are bound for: the latents scaled in F32 and cast, `fc1`, the norm, `fc2`, and the output
    /// times the mask of its row (`bf16(y * mask)`, 0 or 1 a row) when a mask is given. The
    /// other projector runs over zeros and is not read.
    #[cfg(test)]
    pub fn stream(
        &mut self,
        projector: Projector,
        latents: &[f32],
        mask: Option<&[i32]>,
    ) -> Result<Vec<bf16>> {
        let (rows, hidden, latent) = (self.widest, self.hidden, self.latent_dim);
        ensure!(
            latents.len() == rows * latent,
            "a stream takes {} latents of {} rows, not {}",
            latent,
            rows,
            latents.len()
        );
        ensure!(
            mask.is_none_or(|mask| mask.len() == rows),
            "a stream's mask holds a value a row"
        );
        let (block, masked) = (projector.block(), mask.is_some());
        let masks: Vec<i32> = (0..2 * rows)
            .map(|index| match mask {
                Some(mask) if index / rows == block => mask[index % rows],
                _ => 0,
            })
            .collect();
        let source = self.scratch.latents.device_ptr(&self.stream).0;
        self.stream
            .memcpy_htod(latents, &mut self.scratch.latents)?;
        self.scale_f32(rows, source, block)?;
        self.stream.memcpy_htod(&masks, &mut self.masks)?;
        let (scaled, output) = (
            at(
                &self.scratch.scaled,
                &self.stream,
                block * self.widest * latent,
            ),
            at(&self.scratch.output, &self.stream, 0),
        );
        if self.mask_on_latents {
            self.mask(scaled, rows, latent, block)?;
        }
        self.project(rows, output)?;
        let rows_of = at(
            &self.scratch.output,
            &self.stream,
            block * self.widest * hidden,
        );
        let unmasked =
            self.stream.clone_dtoh(&self.scratch.output.slice(
                block * self.widest * hidden..block * self.widest * hidden + rows * hidden,
            ))?;
        if masked && !self.mask_on_latents {
            self.mask(rows_of, rows, hidden, block)?;
        }
        self.unmasked = unmasked;
        Ok(self.stream.clone_dtoh(
            &self
                .scratch
                .output
                .slice(block * self.widest * hidden..block * self.widest * hidden + rows * hidden),
        )?)
    }

    /// The rows of the last projection before the mask.
    #[cfg(test)]
    pub fn projector_output(&self) -> &[bf16] {
        &self.unmasked
    }

    /// The latents `normalized [rows, latent]` unscaled in F32, the publisher's form:
    /// `x / latent_scale - latent_bias`.
    #[cfg(test)]
    pub fn unscale(&mut self, normalized: &[bf16]) -> Result<Vec<f32>> {
        let (rows, latent) = (self.rows, self.latent_dim);
        ensure!(
            normalized.len() == rows * latent,
            "the unscale takes {} latents of {} rows, not {}",
            latent,
            rows,
            normalized.len()
        );
        let (scale, bias) = (self.latent_scale, self.latent_bias);
        self.stream
            .memcpy_htod(normalized, &mut self.scratch.sample)?;
        let site = self.site(rows)?;
        let unscaled = site.scratch.unscaled.device_ptr(site.stream).0;
        site.unscale(
            at(&site.scratch.sample, site.stream, 0),
            unscaled,
            scale,
            bias,
            rows * latent,
        )?;
        Ok(self.stream.clone_dtoh(&self.scratch.unscaled)?)
    }

    /// The head's sample over its rows: `hidden [rows, hidden]`, `noise [rows, latent]` and a
    /// guidance a row give the normalized latents. `taps` takes the rows of every stage in the
    /// publisher's order.
    #[cfg(test)]
    pub fn sample(
        &mut self,
        hidden: &[bf16],
        noise: &[bf16],
        guidance: &[f32],
        taps: Option<&mut Vec<Vec<bf16>>>,
    ) -> Result<Vec<bf16>> {
        ensure!(
            hidden.len() == self.rows * self.hidden && noise.len() == self.rows * self.latent_dim,
            "the head takes {} hidden and {} noise values of {} rows, not {} and {}",
            self.rows * self.hidden,
            self.rows * self.latent_dim,
            self.rows,
            hidden.len(),
            noise.len()
        );
        self.set_guidance(guidance)?;
        self.stream
            .memcpy_htod(hidden, &mut self.scratch.hidden_a.slice_mut(..hidden.len()))?;
        self.stream.memcpy_htod(noise, &mut self.scratch.sample)?;
        self.taping = taps.is_some();
        self.head()?;
        let sample = self.stream.clone_dtoh(&self.scratch.sample)?;
        if let Some(taps) = taps {
            *taps = self.tape()?;
        }
        Ok(sample)
    }

    /// A test's plant: the mask falls on the scaled latents, not on the projector's output.
    #[cfg(test)]
    pub fn plant_mask_on_latents(&mut self) {
        self.mask_on_latents = true;
    }

    /// A test's plant: the shift and the scale of one layer's ada change places.
    #[cfg(test)]
    pub fn swap_ada_thirds(&mut self, layer: usize) -> Result<()> {
        let weight = self
            .weights
            .get_mut(&format!("head.layers.{layer}.ada.weight"))
            .context("no ada of that layer")?;
        let stream = &self.stream;
        let mut rows: Vec<bf16> = stream.clone_dtoh(weight)?;
        let third = rows.len() / 3;
        for index in 0..third {
            rows.swap(index, index + third);
        }
        Ok(stream.memcpy_htod(&rows, weight)?)
    }
}
