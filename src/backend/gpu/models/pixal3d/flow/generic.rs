use super::*;

pub(super) fn heun_schedule(rows: usize, steps: usize) -> Result<Vec<(f32, f32)>> {
    ensure!(rows > 0 && steps > 0, "invalid Heun schedule extent");
    let warp =
        ((19.0 * rows as f64 - 20000.0) / (3.0 * rows as f64 + 60000.0)).clamp(1.0, 5.0) as f32;
    let rational = |t: f32, scale: f32| scale * t / (1.0 + (scale - 1.0) * t);
    let delta = 1.0 / steps as f32;
    let warped: Vec<_> = (0..=steps)
        .map(|i| {
            let base = if i <= (steps / 2) {
                1.0 - i as f32 * delta
            } else {
                (steps - i) as f32 * delta
            };
            rational(rational(base, 2.0), warp)
        })
        .collect();
    let sigmas: Vec<_> = warped.iter().map(|&t| 0.002 + 0.998 * t).collect();
    Ok((0..steps)
        .map(|i| {
            (
                sigmas[i] * (1.0 + if warped[i] > 0.985 { 0.04 } else { 0.002 }),
                sigmas[i + 1],
            )
        })
        .collect())
}

impl<T: FlowElement> Flow<T> {
    pub(super) fn linear_f32(
        &self,
        linear: Linear<f32>,
        rows: usize,
        input: u64,
        output: u64,
        silu: bool,
    ) -> Result<()> {
        run_linear_f32(
            &self.device,
            &self.blas,
            &self.kernels,
            linear,
            rows,
            [input, output],
            silu,
        )
    }
    pub(in crate::backend::gpu::models::pixal3d) fn set_times(
        &mut self,
        times: &[f32],
    ) -> Result<()> {
        ensure!(
            !times.is_empty() && times.len() <= self.steps && times.iter().all(|x| x.is_finite()),
            "invalid flow time setup"
        );
        let d = &self.device;
        let batch = begin_fp16_batch(d.info.arch.fp16_stored_half(), &d.stream)?;
        let n = times.len();
        let h = self.spec.model_channels;
        let half = self.time[0].weight.shape[1] as usize / 2;
        let t = d.stream.clone_htod(times)?;
        let freq: Vec<_> = (0..half)
            .map(|i| (-10000f64.ln() as f32 * i as f32 / half as f32).exp())
            .collect();
        let freq = d.stream.clone_htod(&freq)?;
        let embed = d.stream.alloc_zeros::<f32>(n * half * 2)?;
        let first = d.stream.alloc_zeros::<f32>(n * h)?;
        let second = d.stream.alloc_zeros::<f32>(n * h)?;
        let all = d.stream.alloc_zeros::<f32>(n * 6 * h)?;
        unsafe {
            d.stream
                .launch_builder(&self.kernels.sinusoid)
                .arg(&t)
                .arg(&freq)
                .arg(&embed)
                .arg(&(n as u32))
                .arg(&(half as u32))
                .arg(&0i32)
                .launch(flat(n * half))?;
        }
        self.linear_f32(self.time[0], n, ptr(&embed, d), ptr(&first, d), true)?;
        self.linear_f32(self.time[1], n, ptr(&first, d), ptr(&second, d), false)?;
        if T::HALF {
            self.kernels
                .cast(d, ptr(&second, d), ptr(&self.time_embeddings, d), n * h)?;
        }
        let zero = d.stream.alloc_zeros::<f32>(h)?;
        unsafe {
            d.stream
                .launch_builder(&self.kernels.silu)
                .arg(&second)
                .arg(&zero)
                .arg(&second)
                .arg(&((n * h) as u32))
                .arg(&(h as u32))
                .launch(flat(n * h))?;
        }
        self.linear_f32(self.time[2], n, ptr(&second, d), ptr(&all, d), false)?;
        self.kernels
            .cast(d, ptr(&all, d), ptr(&self.mods, d), n * 6 * h)?;
        batch.finish()?;
        self.time_count = n;
        Ok(())
    }
    pub(in crate::backend::gpu::models::pixal3d) fn prepare_contexts(
        &mut self,
        contexts: &[&Conditioning<T>],
    ) -> Result<()> {
        self.context_bindings = [None, None];
        ensure!(
            !contexts.is_empty() && contexts.len() <= 2,
            "context cache requires one or two conditions"
        );
        ensure!(
            contexts.len() == 1 || !Rc::ptr_eq(&contexts[0].identity, &contexts[1].identity),
            "context cache conditions must have distinct identities"
        );
        for condition in contexts {
            validate_conditioning_origin(&condition.origin, &self.origin)?;
            ensure!(
                condition.global.context() == &self.device.ctx,
                "context cache device differs"
            );
            ensure!(
                condition.global.len()
                    == (if T::HALF { 2917 } else { 5 }) * self.spec.cond_channels,
                "context cache input extent differs"
            );
        }
        let Some(cache) = &self.context_cache else {
            return Ok(());
        };
        ensure!(T::HALF, "context cache requires F16");
        #[cfg(test)]
        let before = self.kernels.context_chains.get();
        let batch = begin_fp16_batch(
            self.device.info.arch.fp16_stored_half(),
            &self.device.stream,
        )?;
        let base = ptr(cache, &self.device);
        for (slot, condition) in contexts.iter().enumerate() {
            for (index, block) in self.blocks.iter().enumerate() {
                let offsets = context_cache_offsets(
                    [self.blocks.len(), 2917, self.spec.model_channels],
                    slot,
                    index,
                )?;
                self.kernels.prepare_cross_kv(
                    &self.device,
                    &self.blas,
                    block.cross_kv,
                    ptr(&condition.global, &self.device),
                    [
                        ptr(&self.work.cross_kv, &self.device),
                        base + (offsets[0] * size_of::<T>()) as u64,
                        base + (offsets[1] * size_of::<T>()) as u64,
                    ],
                    2917,
                )?;
            }
        }
        batch.finish()?;
        for (binding, condition) in self.context_bindings.iter_mut().zip(contexts) {
            *binding = Some(condition.identity.clone());
        }
        #[cfg(test)]
        println!(
            "F16_CONTEXT_CACHE_FILL contexts={} blocks={} chains={} setup_only=true",
            contexts.len(),
            self.blocks.len(),
            self.kernels.context_chains.get() - before
        );
        Ok(())
    }
    pub(in crate::backend::gpu::models::pixal3d) fn context_slot(
        &self,
        condition: &Conditioning<T>,
    ) -> Result<Option<usize>> {
        if self.context_cache.is_none() {
            return Ok(None);
        }
        #[cfg(test)]
        if self.context_reference {
            return Ok(None);
        }
        Ok(Some(conditioning_cache_slot(
            &self.context_bindings,
            &condition.identity,
        )?))
    }
    pub fn conditioning(
        &self,
        global: &[f32],
        projected: &[f32],
        coordinates: &[[i32; 3]],
    ) -> Result<Conditioning<T>> {
        ensure!(
            coordinates == self.coordinates,
            "conditioning coordinate rows differ from flow setup"
        );
        ensure!(
            global.len() == (if T::HALF { 2917 } else { 5 }) * self.spec.cond_channels
                && projected.len()
                    == if T::HALF {
                        0
                    } else {
                        self.rows * self.spec.projection_width()
                    },
            "flow conditioning shape mismatch"
        );
        ensure!(
            global.iter().chain(projected).all(|x| x.is_finite()),
            "non-finite conditioning"
        );
        let fp16_store = self.device.info.arch.fp16_stored_half();
        let cast = |values: &[f32]| -> Result<_> {
            let values = T::encode_host("flow conditioning", values, fp16_store)?;
            Ok(self.device.stream.clone_htod(&values)?)
        };
        Ok(Conditioning {
            origin: self.origin.clone(),
            identity: Rc::new(()),
            global: cast(global)?,
            projected: cast(projected)?,
            concat: None,
        })
    }
    pub fn conditioning_device(
        &self,
        global: &CudaSlice<f32>,
        coordinates: &[[i32; 3]],
    ) -> Result<Conditioning<T>> {
        ensure!(T::HALF, "device image conditioning requires F16 flow");
        ensure!(
            coordinates == self.coordinates,
            "conditioning coordinate rows differ from flow setup"
        );
        ensure!(
            global.context() == &self.device.ctx,
            "conditioning device context differs from flow setup"
        );
        ensure!(
            global.len() == 2917 * self.spec.cond_channels,
            "device conditioning shape mismatch"
        );
        Ok(Conditioning {
            origin: self.origin.clone(),
            identity: Rc::new(()),
            global: self.cast_conditioning(global)?,
            projected: self.device.stream.alloc_zeros(0)?,
            concat: None,
        })
    }
    pub fn conditioning_projected(
        &self,
        image: &crate::backend::ProjectedConditioning,
        views: &[crate::backend::ProjectionCamera],
    ) -> Result<Conditioning<T>> {
        let (global, projected) = image.binding(
            &self.coordinates,
            crate::backend::PixalConditioningShape {
                image_side: if self.spec.resolution <= 32 {
                    512
                } else {
                    1024
                },
                grid_side: self
                    .projection_grid
                    .context("projected conditioning requires grid setup")?,
                naf_side: self.spec.sparse().then_some(if self.spec.texture() {
                    1024
                } else {
                    512
                }),
            },
            self.request
                .as_ref()
                .context("projected conditioning requires request setup")?,
            views,
        )?;
        ensure!(
            global.len() == 5 * self.spec.cond_channels
                && projected.len() == self.rows * self.spec.projection_width(),
            "device projected conditioning shape mismatch"
        );
        Ok(Conditioning {
            origin: self.origin.clone(),
            identity: Rc::new(()),
            global: self.cast_conditioning(global)?,
            projected: self.cast_conditioning(projected)?,
            concat: None,
        })
    }
    pub(super) fn cast_conditioning(&self, input: &CudaSlice<f32>) -> Result<CudaSlice<T>> {
        downcast_f32_to_flow(&self.device, &self.pixal_ops, input)
    }
    pub fn condition_shape(
        &self,
        condition: &mut Conditioning<T>,
        physical_shape: &[f32],
        coordinates: &[[i32; 3]],
    ) -> Result<()> {
        validate_conditioning_origin(&condition.origin, &self.origin)?;
        ensure!(
            coordinates == self.coordinates,
            "shape condition coordinate rows differ"
        );
        ensure!(
            physical_shape.len() == self.rows * self.spec.out_channels
                && physical_shape.iter().all(|x| x.is_finite()),
            "invalid shape condition"
        );
        let values = self.device.stream.clone_htod(physical_shape)?;
        self.bind_shape(condition, values)
    }
    pub fn condition_shape_device(
        &self,
        condition: &mut Conditioning<T>,
        physical_shape: &CudaSlice<f32>,
        coordinates: &[[i32; 3]],
    ) -> Result<()> {
        validate_conditioning_origin(&condition.origin, &self.origin)?;
        ensure!(
            coordinates == self.coordinates
                && physical_shape.len() == self.rows * self.spec.out_channels,
            "shape condition extent/coordinate mismatch"
        );
        let values = self.device.stream.alloc_zeros(physical_shape.len())?;
        finite_copy(
            &self.device,
            &self.pixal_ops.copy_finite_f32,
            physical_shape,
            &values,
        )?;
        self.bind_shape(condition, values)
    }
    pub(super) fn bind_shape(
        &self,
        condition: &mut Conditioning<T>,
        mut values: CudaSlice<f32>,
    ) -> Result<()> {
        let normalization = self
            .normalization
            .as_ref()
            .context("texture flow required")?;
        channel_transform(
            &self.device,
            &self.pixal_ops,
            &mut values,
            [&normalization[0][0], &normalization[0][1]],
            true,
        )?;
        condition.concat = Some(values);
        Ok(())
    }
    pub(in crate::backend::gpu::models::pixal3d) fn block<const CONTROL: bool>(
        &mut self,
        index: usize,
        modulation: u64,
        conditioning: &Conditioning<T>,
        cache_slot: Option<usize>,
    ) -> Result<()> {
        let d = &self.device;
        let n = self.rows;
        let h = self.spec.model_channels;
        let heads = self.spec.num_heads;
        let dim = h / heads;
        let ff = self.spec.feed_forward_width();
        let b = &self.blocks[index];
        let k = &self.kernels;
        let hidden = ptr(&self.work.hidden, d);
        let norm = ptr(&self.work.norm, d);
        let projected = ptr(&self.work.projected, d);
        let q = ptr(&self.work.q, d);
        let key = ptr(&self.work.k, d);
        let value = ptr(&self.work.v, d);
        let kn = ptr(&self.work.kn, d);
        let attention = ptr(&self.work.attention, d);
        let bm = ptr(&self.work.block_mod, d);
        k.add_modulation(d, modulation, b.modulation, bm, 6 * h)?;
        let row_fused = T::HALF;
        #[cfg(test)]
        let row_fused = row_fused && !k.row_norm_reference;
        let producer_bias = if T::HALF {
            Some(
                k.producer_bias
                    .as_ref()
                    .context("F16 producer bias not prepared")?,
            )
        } else {
            None
        };
        #[cfg(test)]
        let producer_bias = producer_bias.filter(|_| !k.bias_reference && row_fused);
        if let Some(preparation) = producer_bias {
            preparation.row(
                d,
                [hidden, 0, bm, 0, 0],
                [norm, ptr(&self.work.qkv, d), b.qkv.bias.ptr],
                0,
            )?;
        } else if row_fused {
            k.prepare_row_norm(d, [hidden, 0, bm, 0, 0], norm, [n, h], 0)?;
        } else {
            k.norm(d, hidden, norm, [n, h], [0, 0], (1e-6, false))?;
            self.modulate(norm, bm, 0)?;
        }
        if producer_bias.is_some() {
            b.qkv
                .run_prefilled(&self.blas, n, norm, ptr(&self.work.qkv, d))?;
        } else {
            b.qkv.run(&self.blas, n, norm, ptr(&self.work.qkv, d))?;
        }
        let fused = T::HALF;
        #[cfg(test)]
        let fused = fused && !k.qkv_reference;
        if fused {
            k.prepare_qkv(
                d,
                [
                    ptr(&self.work.qkv, d),
                    ptr(&self.phases, d),
                    b.gamma[0],
                    b.gamma[1],
                ],
                [q, kn, value],
                n,
            )?;
        } else {
            k.prepare_qkv_separate(
                d,
                [
                    ptr(&self.work.qkv, d),
                    ptr(&self.phases, d),
                    b.gamma[0],
                    b.gamma[1],
                ],
                [q, key, kn, value],
                n,
            )?;
        }
        if !T::HALF {
            k.rope_qk(d, q, kn, &self.phases, n)?;
        }
        if CONTROL {
            zero_attention_tail(
                d,
                &self.pixal_ops.zero_head_tail_f16,
                [q, kn, value],
                [n, n, n],
                h,
            )?;
        }
        T::attention(
            &mut self.flash,
            &self.work.q,
            &self.work.kn,
            &self.work.v,
            &mut self.work.attention,
            Shape {
                rows: n,
                start: 0,
                capacity: n,
                q_heads: heads,
                kv_heads: heads,
                head_dim: dim,
                causal: false,
                window_left: None,
            },
            [0, 0],
        )?;
        b.self_out.run(&self.blas, n, attention, projected)?;
        if let Some(preparation) = producer_bias {
            preparation.row(
                d,
                [
                    hidden,
                    projected,
                    bm + (2 * h * 4) as u64,
                    b.norm_weight,
                    b.norm_bias,
                ],
                [norm, q, b.cross_q.bias.ptr],
                1,
            )?;
        } else if row_fused {
            k.prepare_row_norm(
                d,
                [
                    hidden,
                    projected,
                    bm + (2 * h * 4) as u64,
                    b.norm_weight,
                    b.norm_bias,
                ],
                norm,
                [n, h],
                1,
            )?;
        } else {
            self.gated_add(projected, bm, 2)?;
            k.norm(
                d,
                hidden,
                norm,
                [n, h],
                [b.norm_weight, b.norm_bias],
                (1e-6, false),
            )?;
        }
        if producer_bias.is_some() {
            b.cross_q.run_prefilled(&self.blas, n, norm, q)?;
        } else {
            b.cross_q.run(&self.blas, n, norm, q)?;
        }
        if T::HALF {
            let context_rows = conditioning.global.len() / self.spec.cond_channels;
            let (keys, values, offsets) = if let Some(slot) = cache_slot {
                let cache = self
                    .context_cache
                    .as_ref()
                    .context("context cache missing")?;
                let offsets =
                    context_cache_offsets([self.blocks.len(), context_rows, h], slot, index)?;
                ensure!(
                    offsets[1] + context_rows * h <= cache.len(),
                    "context cache slot exceeds capacity"
                );
                (cache, cache, offsets)
            } else {
                b.cross_kv.run(
                    &self.blas,
                    context_rows,
                    ptr(&conditioning.global, d),
                    ptr(&self.work.cross_kv, d),
                )?;
                k.unpack(
                    d,
                    ptr(&self.work.cross_kv, d),
                    [0, ptr(&self.work.cross_kn, d), ptr(&self.work.cross_v, d)],
                    context_rows,
                    2,
                )?;
                #[cfg(test)]
                k.context_chains.set(k.context_chains.get() + 1);
                (&self.work.cross_kn, &self.work.cross_v, [0, 0])
            };
            let CrossAttention::F16(cross) = &mut self.cross else {
                anyhow::bail!("F16 cross binding missing");
            };
            if CONTROL {
                zero_attention_tail(
                    d,
                    &self.pixal_ops.zero_head_tail_f16,
                    [
                        q,
                        ptr(keys, d) + (offsets[0] * size_of::<T>()) as u64,
                        ptr(values, d) + (offsets[1] * size_of::<T>()) as u64,
                    ],
                    [n, context_rows, context_rows],
                    h,
                )?;
            }
            T::attention(
                cross,
                &self.work.q,
                keys,
                values,
                &mut self.work.attention,
                Shape {
                    rows: n,
                    start: 0,
                    capacity: context_rows,
                    q_heads: heads,
                    kv_heads: heads,
                    head_dim: dim,
                    causal: false,
                    window_left: None,
                },
                offsets,
            )?;
            b.cross_out.run(&self.blas, n, attention, projected)?;
            if !row_fused {
                k.residual(d, hidden, projected, n * h)?;
            }
        } else {
            b.cross_kv.run(
                &self.blas,
                5,
                ptr(&conditioning.global, d),
                ptr(&self.work.cross_kv, d),
            )?;
            k.unpack(
                d,
                ptr(&self.work.cross_kv, d),
                [0, ptr(&self.work.cross_k, d), ptr(&self.work.cross_v, d)],
                5,
                2,
            )?;
            k.l2(d, q, q, b.gamma[2], n, false)?;
            k.l2(
                d,
                ptr(&self.work.cross_k, d),
                ptr(&self.work.cross_kn, d),
                b.gamma[3],
                5,
                true,
            )?;
            k.upcast(d, q, ptr(&self.work.cross_q32, d), n * h)?;
            k.upcast(
                d,
                ptr(&self.work.cross_kn, d),
                ptr(&self.work.cross_k32, d),
                5 * h,
            )?;
            k.upcast(
                d,
                ptr(&self.work.cross_v, d),
                ptr(&self.work.cross_v32, d),
                5 * h,
            )?;
            let q32 = view(
                &self.work.cross_q32,
                &d.stream,
                0,
                [heads as u32, n as u32, dim as u32],
                [dim as u64, h as u64, 1],
            )?;
            let k32 = dense(&self.work.cross_k32, d, [heads as u32, 5, dim as u32])?;
            let v32 = dense(&self.work.cross_v32, d, [heads as u32, 5, dim as u32])?;
            let out32 = view(
                &self.work.cross_out32,
                &d.stream,
                0,
                [heads as u32, n as u32, dim as u32],
                [dim as u64, h as u64, 1],
            )?;
            let CrossAttention::F32(cross) = &mut self.cross else {
                anyhow::bail!("F32 cross binding missing");
            };
            cross.run(
                &self.blas,
                q32,
                k32,
                v32,
                &mut TensorMut(out32),
                F32Mask {
                    causal: false,
                    valid_keys: 5,
                    query_base: 0,
                    window: 0,
                },
            )?;
            k.cast(d, ptr(&self.work.cross_out32, d), attention, n * h)?;
            b.cross_out.run(&self.blas, n, attention, projected)?;
            b.projection
                .context("projected cross branch missing")?
                .run(&self.blas, n, ptr(&conditioning.projected, d), norm)?;
            k.residual(d, norm, projected, n * h)?;
            k.residual(d, hidden, norm, n * h)?;
        }
        if let Some(preparation) = producer_bias {
            preparation.row(
                d,
                [hidden, projected, bm + (3 * h * 4) as u64, 0, 0],
                [norm, ptr(&self.work.ff, d), b.fc1.bias.ptr],
                2,
            )?;
        } else if row_fused {
            k.prepare_row_norm(
                d,
                [hidden, projected, bm + (3 * h * 4) as u64, 0, 0],
                norm,
                [n, h],
                2,
            )?;
        } else {
            k.norm(d, hidden, norm, [n, h], [0, 0], (1e-6, false))?;
            self.modulate(norm, bm, 3)?;
        }
        if producer_bias.is_some() {
            b.fc1
                .run_prefilled(&self.blas, n, norm, ptr(&self.work.ff, d))?;
        } else {
            b.fc1.run(&self.blas, n, norm, ptr(&self.work.ff, d))?;
        }
        if let Some(preparation) = producer_bias {
            preparation.gelu(d, ptr(&self.work.ff, d), projected, b.fc2.bias.ptr)?;
        } else {
            k.gelu(d, ptr(&self.work.ff, d), n, ff)?;
        }
        if producer_bias.is_some() {
            b.fc2
                .run_prefilled(&self.blas, n, ptr(&self.work.ff, d), projected)?;
        } else {
            b.fc2.run(&self.blas, n, ptr(&self.work.ff, d), projected)?;
        }
        self.gated_add(projected, bm, 5)?;
        Ok(())
    }
    pub(super) fn modulate(&self, values: u64, modulation: u64, part: usize) -> Result<()> {
        let h = self.spec.model_channels;
        let shift = modulation + (part * h * size_of::<T::Parameters>()) as u64;
        let scale = shift + (h * size_of::<T::Parameters>()) as u64;
        let launch = || unsafe {
            self.device
                .stream
                .launch_builder(&self.kernels.modulate)
                .arg(&values)
                .arg(&shift)
                .arg(&scale)
                .arg(&self.work.row_index)
                .arg(&values)
                .arg(&(self.rows as i32))
                .arg(&(h as i32))
                .arg(&((6 * h) as u64))
                .arg(&1u32)
                .launch(crate::backend::gpu::LaunchConfig {
                    grid_dim: (self.rows as u32, h.div_ceil(256) as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            Ok(())
        };
        run_fp16_fault(&self.kernels.modulate_fault, &self.device.stream, launch)
    }
    pub(super) fn gated_add(&self, values: u64, modulation: u64, part: usize) -> Result<()> {
        let h = self.spec.model_channels;
        let gate = modulation + (part * h * size_of::<T::Parameters>()) as u64;
        let launch = || unsafe {
            self.device
                .stream
                .launch_builder(&self.kernels.gated)
                .arg(&self.work.hidden)
                .arg(&values)
                .arg(&gate)
                .arg(&self.work.row_index)
                .arg(&(self.rows as i32))
                .arg(&(h as i32))
                .arg(&((6 * h) as u64))
                .arg(&1u32)
                .launch(crate::backend::gpu::LaunchConfig {
                    grid_dim: (self.rows as u32, h.div_ceil(256) as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            Ok(())
        };
        run_fp16_fault(&self.kernels.modulate_fault, &self.device.stream, launch)
    }
    pub(in crate::backend::gpu::models::pixal3d) fn forward(
        &mut self,
        input: &CudaSlice<f32>,
        time: usize,
        conditioning: &Conditioning<T>,
        output: &mut CudaSlice<f32>,
    ) -> Result<()> {
        self.forward_observe(input, time, conditioning, output, |_, _| Ok(()))
    }
    pub(in crate::backend::gpu::models::pixal3d) fn forward_observe(
        &mut self,
        input: &CudaSlice<f32>,
        time: usize,
        conditioning: &Conditioning<T>,
        output: &mut CudaSlice<f32>,
        mut observe: impl FnMut(&Self, usize) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            time < self.time_count
                && input.len()
                    == self.io.as_ref().map_or(self.rows, |io| io.rows) * self.spec.out_channels
                && output.len() == input.len(),
            "flow input/time extent differs from setup"
        );
        validate_conditioning_origin(&conditioning.origin, &self.origin)?;
        let cache_slot = self.context_slot(conditioning)?;
        #[cfg(test)]
        let context_chains = self.kernels.context_chains.get();
        ensure!(
            conditioning.global.len() == (if T::HALF { 2917 } else { 5 }) * self.spec.cond_channels
                && conditioning.projected.len()
                    == if T::HALF {
                        0
                    } else {
                        self.rows * self.spec.projection_width()
                    },
            "conditioning belongs to different flow geometry"
        );
        let n = self.rows;
        let h = self.spec.model_channels;
        let batch = begin_fp16_batch(
            self.device.info.arch.fp16_stored_half(),
            &self.device.stream,
        )?;
        if let Some(io) = &mut self.io {
            let d = &self.device;
            let embedding = ptr(&self.time_embeddings, d) + (time * h * 2) as u64;
            io.encode(
                d,
                &self.blas,
                &self.kernels,
                self.input,
                [ptr(input, d), embedding, ptr(&self.work.hidden, d)],
            )?;
        } else {
            let input_ptr = if self.spec.texture() {
                let concat = conditioning
                    .concat
                    .as_ref()
                    .context("texture shape condition missing")?;
                ensure!(concat.len() == input.len(), "shape concat extent mismatch");
                unsafe {
                    self.device
                        .stream
                        .launch_builder(&self.kernels.concat)
                        .arg(input)
                        .arg(concat)
                        .arg(&self.work.input_rows)
                        .arg(&(n as i64))
                        .arg(&(self.spec.out_channels as i32))
                        .arg(&(self.spec.out_channels as i32))
                        .launch(flat(n * self.spec.in_channels))?;
                }
                ptr(&self.work.input_rows, &self.device)
            } else if self.spec.sparse() {
                ptr(input, &self.device)
            } else {
                unsafe {
                    self.device
                        .stream
                        .launch_builder(&self.kernels.transpose)
                        .arg(input)
                        .arg(&self.work.input_rows)
                        .arg(&(self.spec.in_channels as i64))
                        .arg(&(n as i64))
                        .launch(flat(input.len()))?;
                }
                ptr(&self.work.input_rows, &self.device)
            };
            self.linear_f32(
                self.input,
                n,
                input_ptr,
                ptr(&self.work.outer, &self.device),
                false,
            )?;
            self.kernels.cast(
                &self.device,
                ptr(&self.work.outer, &self.device),
                ptr(&self.work.hidden, &self.device),
                n * h,
            )?;
        }
        let modulation = ptr(&self.mods, &self.device) + (time * 6 * h * 2) as u64;
        for i in 0..self.blocks.len() {
            self.block::<false>(i, modulation, conditioning, cache_slot)?;
            observe(self, i)?;
        }
        #[cfg(test)]
        if T::HALF {
            let chains = self.kernels.context_chains.get() - context_chains;
            ensure!(
                chains
                    == if cache_slot.is_some() {
                        0
                    } else {
                        self.blocks.len()
                    },
                "flow context projection count differs from prepared mode"
            );
            println!(
                "F16_CONTEXT_FORWARD enabled={} chains={chains} blocks={} setup_only=false",
                cache_slot.is_some(),
                self.blocks.len()
            );
        }
        if let Some(io) = &mut self.io {
            let d = &self.device;
            io.decode(
                d,
                &self.blas,
                &self.kernels,
                self.output,
                ptr(&self.work.hidden, d),
                ptr(output, d),
            )?;
            return batch.finish();
        }
        self.kernels.upcast(
            &self.device,
            ptr(&self.work.hidden, &self.device),
            ptr(&self.work.outer, &self.device),
            n * h,
        )?;
        self.kernels.norm(
            &self.device,
            ptr(&self.work.outer, &self.device),
            ptr(&self.work.outer, &self.device),
            [n, h],
            [0, 0],
            (1e-5, true),
        )?;
        let out = if self.spec.sparse() {
            ptr(output, &self.device)
        } else {
            ptr(&self.work.output_rows, &self.device)
        };
        self.linear_f32(
            self.output,
            n,
            ptr(&self.work.outer, &self.device),
            out,
            false,
        )?;
        if !self.spec.sparse() {
            unsafe {
                self.device
                    .stream
                    .launch_builder(&self.kernels.transpose)
                    .arg(&out)
                    .arg(&*output)
                    .arg(&(n as i64))
                    .arg(&(self.spec.out_channels as i64))
                    .launch(flat(output.len()))?;
            }
        }
        batch.finish()?;
        Ok(())
    }
}

pub(in crate::backend::gpu::models::pixal3d) fn downcast_f32_to_flow<T: FlowElement>(
    d: &Device,
    ops: &PixalOps,
    input: &CudaSlice<f32>,
) -> Result<CudaSlice<T>> {
    wait_input(d, input)?;
    let mut output = d.stream.alloc_zeros(input.len())?;
    let use_f16 = T::HALF || d.info.arch.fp16_stored_half();
    let launch = || -> Result<()> {
        unsafe {
            d.stream
                .launch_builder(if use_f16 {
                    &ops.downcast_f16
                } else {
                    &ops.downcast_bf16
                })
                .arg(input)
                .arg(&mut output)
                .arg(&u32::try_from(input.len())?)
                .launch(flat(input.len()))?;
        }
        Ok(())
    };
    run_fp16_fault_when(&ops.vision_fault, use_f16, &d.stream, launch)?;
    Ok(output)
}
