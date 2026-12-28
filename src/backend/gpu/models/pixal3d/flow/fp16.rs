use super::generic::heun_schedule;
use super::*;

impl Flow<f16> {
    pub fn sample_heun(
        &mut self,
        noise: &[f32],
        positive: &Conditioning<f16>,
        negative: &Conditioning<f16>,
    ) -> Result<Vec<f32>> {
        let rows = self.io.as_ref().context("sparse IO missing")?.rows;
        ensure!(
            noise.len() == rows * self.spec.in_channels,
            "Heun noise extent differs from setup"
        );
        validate_conditioning_origin(&positive.origin, &self.origin)?;
        validate_conditioning_origin(&negative.origin, &self.origin)?;
        let times = heun_schedule(rows, 25)?;
        let model_times: Vec<_> = times
            .iter()
            .flat_map(|&(time, next)| [time * 1000.0, next * 1000.0])
            .collect();
        self.set_times(&model_times)?;
        let mut state = Sampler::new(&self.device, noise, true)?;
        self.prepare_contexts(&[positive, negative])?;
        #[cfg(test)]
        let mut context_defects = 0;
        #[cfg(test)]
        let mut bias_defects = 0;
        #[cfg(test)]
        let mut attention_defects = 0;
        #[cfg(test)]
        let mut gather_defects = 0;
        #[cfg(test)]
        let mut norm_silu_defects = 0;
        let negative_values = state
            .negative
            .as_mut()
            .context("Heun negative buffer missing")?;
        let x0 = state.x0.as_mut().context("Heun predictor buffer missing")?;
        let positive_x0 = state
            .positive_x0
            .as_mut()
            .context("Heun corrector buffer missing")?;
        let update = self.pixal_ops.heun_update_f32.clone();
        for (step, &(time, next)) in times.iter().enumerate() {
            for (stage, t) in [time, next].into_iter().enumerate() {
                let input = if stage == 0 { &state.state } else { &*x0 };
                self.forward(input, 2 * step + stage, positive, &mut state.positive)?;
                #[cfg(test)]
                if step == 0 && stage == 0 {
                    let compact = self.device.stream.clone_dtoh(&state.positive)?;
                    tests::flow_norm_silu_identity(
                        self,
                        input,
                        positive,
                        &mut state.positive,
                        &compact,
                        &mut norm_silu_defects,
                    )?;
                    tests::flow_gather_identity(
                        self,
                        input,
                        positive,
                        &mut state.positive,
                        &compact,
                        &mut gather_defects,
                    )?;
                    tests::flow_attention_identity(
                        self,
                        input,
                        positive,
                        &mut state.positive,
                        &compact,
                        &mut attention_defects,
                    )?;
                    tests::flow_context_identity(
                        self,
                        input,
                        positive,
                        &mut state.positive,
                        &compact,
                        &mut context_defects,
                    )?;
                    tests::flow_bias_identity(
                        self,
                        input,
                        positive,
                        &mut state.positive,
                        &compact,
                        &mut bias_defects,
                    )?;
                }
                let output = if stage == 0 {
                    &mut state.velocity
                } else {
                    &mut *positive_x0
                };
                let scale = if t >= 1.0 {
                    4.0
                } else if t >= 0.7 {
                    10.0 * (t * t)
                } else {
                    1.0
                };
                if scale != 1.0 {
                    self.forward(input, 2 * step + stage, negative, negative_values)?;
                    unsafe {
                        self.device
                            .stream
                            .launch_builder(&state.guided)
                            .arg(&0u64)
                            .arg(&state.positive)
                            .arg(&*negative_values)
                            .arg(&scale)
                            .arg(&0f32)
                            .arg(&(noise.len() as i64))
                            .arg(&0i32)
                            .arg(&*output)
                            .launch(flat(noise.len()))?;
                    }
                } else {
                    self.device.stream.memcpy_dtod(&state.positive, output)?;
                }
                let target = if stage == 0 {
                    ptr(x0, &self.device)
                } else {
                    ptr(&state.state, &self.device)
                };
                let second = if stage == 0 {
                    0
                } else {
                    ptr(positive_x0, &self.device)
                };
                unsafe {
                    self.device
                        .stream
                        .launch_builder(&update)
                        .arg(&state.state)
                        .arg(&state.velocity)
                        .arg(&second)
                        .arg(&target)
                        .arg(&(noise.len() as u64))
                        .arg(&(time - next))
                        .launch(flat(noise.len()))?;
                }
            }
        }
        let affine = &self.pixal_ops.channel_affine_f32;
        unsafe {
            self.device
                .stream
                .launch_builder(affine)
                .arg(&state.state)
                .arg(&self._f32["output_scale"])
                .arg(&self._f32["output_shift"])
                .arg(&state.state)
                .arg(&(rows as u32))
                .arg(&(self.spec.out_channels as u32))
                .launch(flat(noise.len()))?;
        }
        let values = self.device.stream.clone_dtoh(&state.state)?;
        ensure!(
            values.iter().all(|x| x.is_finite()),
            "non-finite Heun output"
        );
        #[cfg(test)]
        {
            println!(
                "{} F16_CONTEXT_SAMPLER_IDENTITY input_rows={rows} parent_rows={} enabled={} defects={context_defects} threshold_bits=0 timing=false",
                if context_defects == 0 {
                    "PASS"
                } else {
                    "DEFECT"
                },
                self.rows,
                self.context_cache.is_some()
            );
            ensure!(context_defects == 0, "sampler context cache defects");
            println!(
                "{} F16_PRODUCER_BIAS_SAMPLER_IDENTITY input_rows={rows} parent_rows={} enabled={} defects={bias_defects} threshold_bits=0 timing=false",
                if bias_defects == 0 { "PASS" } else { "DEFECT" },
                self.rows,
                self.context_cache.is_some()
            );
            ensure!(bias_defects == 0, "sampler producer bias defects");
            println!(
                "{} F16_Q_REUSE_SAMPLER_IDENTITY input_rows={rows} parent_rows={} enabled={} defects={attention_defects} threshold_bits=0 timing=false",
                if attention_defects == 0 {
                    "PASS"
                } else {
                    "DEFECT"
                },
                self.rows,
                self.context_cache.is_some()
            );
            ensure!(attention_defects == 0, "sampler Q reuse defects");
            println!(
                "{} F16_VECTOR_GATHER_SAMPLER_IDENTITY input_rows={rows} parent_rows={} enabled={} defects={gather_defects} threshold_bits=0 timing=false",
                if gather_defects == 0 {
                    "PASS"
                } else {
                    "DEFECT"
                },
                self.rows,
                self.context_cache.is_some()
            );
            ensure!(gather_defects == 0, "sampler vector gather defects");
            println!(
                "{} F16_NORM_SILU_SAMPLER_IDENTITY input_rows={rows} parent_rows={} defects={norm_silu_defects} threshold_bits=0 timing=false",
                if norm_silu_defects == 0 {
                    "PASS"
                } else {
                    "DEFECT"
                },
                self.rows
            );
            ensure!(norm_silu_defects == 0, "sampler norm SiLU defects");
        }
        Ok(values)
    }

    pub fn open_hi3d(
        device: &Device,
        root: &Path,
        component: &str,
        runtime: &Path,
        coordinates: &[[i32; 3]],
        resolution: usize,
        budget: usize,
    ) -> Result<Self> {
        let checkpoint = Hi3DFlowCheckpoint::open(root, component)?;
        checkpoint.spec.validate_grid(coordinates, resolution)?;
        let spec = checkpoint.spec.flow_spec();
        let sites = SparseSites::new(coordinates.iter().map(|p| [0, p[0], p[1], p[2]]).collect())?;
        let (parent, inverse) = sites.downsample(2)?;
        let rows = parent.coordinates().len();
        ensure!(
            rows <= i32::MAX as usize / (3 * spec.model_channels),
            "flow row extent overflow"
        );
        let device = device.clone();
        device.stream.synchronize()?;
        let (free, total) = device.ctx.mem_get_info()?;
        let used = device.memory_used()?;
        let h = spec.model_channels;
        let context_rows = 2917;
        let steps = 50;
        let io_rows = coordinates.len();
        let count = |factors: &[usize]| {
            factors.iter().try_fold(1usize, |a, &b| {
                a.checked_mul(b)
                    .context("flow placement byte count overflow")
            })
        };
        let work_bytes = count(&[rows, h, 15, 2])?
            .checked_add(count(&[context_rows, h, 4, 2])?)
            .and_then(|n| {
                n.checked_add(
                    rows * 4 + 6 * h * 4 + rows * 96 * 4 + 2 * rows * 22 * 4 + steps * 7 * h * 2,
                )
            })
            .context("flow work bytes overflow")?;
        let residual_bytes = [
            (io_rows, 256, 256),
            (rows, 256, h),
            (io_rows, 2 * h, 256),
            (io_rows, 512, 256),
        ]
        .into_iter()
        .try_fold(0usize, |sum, (n, input, output)| -> Result<usize> {
            let features = count(&[n, input + (2 + usize::from(input != output)) * output, 2])?;
            let maps = count(&[n, 2, 27, 4])?;
            sum.checked_add(features)
                .and_then(|s| s.checked_add(maps + 2 * output))
                .context("sparse residual bytes overflow")
        })?;
        let io_bytes = count(&[io_rows, 2 * 256, 4])?
            .checked_add(count(&[io_rows, 256 + 2 * h + 512 + 256, 2])?)
            .and_then(|n| {
                n.checked_add(
                    rows * (256 + 2 * h) * 2
                        + 2 * h
                        + (2 * io_rows + rows + 1) * 4
                        + residual_bytes,
                )
            })
            .context("sparse IO work bytes overflow")?;
        device.workspace_budget(
            free,
            used,
            budget,
            checkpoint
                .runtime_bytes
                .checked_add(work_bytes)
                .and_then(|n| n.checked_add(io_bytes))
                .context("flow placement bytes overflow")?,
        )?;
        let mut kernels = Kernels::load::<f16>(&device, &spec)?;
        kernels.producer_bias = Some(ProducerBias::new(&device, rows, h)?);
        let pixal_ops = PixalOps::load(&device)?;
        let ops = Ops::new(&device.ctx)?;
        let mut blas = Blas::new(
            &device,
            &ops,
            runtime,
            Rc::new(Closure::new(true, "sparse flow".into())),
        )?;
        blas.prepare_f16_biased()?;
        let mut half = BTreeMap::new();
        let mut float = BTreeMap::new();
        for (name, tensor) in checkpoint.mapped.component_tensors()? {
            if tensor.dtype == "F16" {
                let values: Vec<_> = tensor
                    .data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| f16::from_le_bytes(*b))
                    .collect();
                ensure!(
                    crate::format::tensors::runtime_half_finite(
                        tensor.data,
                        safetensors::Dtype::F16
                    ),
                    "non-finite weight {name}"
                );
                half.insert(name, device.stream.clone_htod(&values)?);
            } else {
                let values: Vec<_> = tensor
                    .data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                ensure!(
                    values.iter().all(|x| x.is_finite()),
                    "non-finite weight {name}"
                );
                float.insert(name, device.stream.clone_htod(&values)?);
            }
        }
        float.insert(
            "output_scale".into(),
            device.stream.clone_htod(&checkpoint.spec.latent_std)?,
        );
        float.insert(
            "output_shift".into(),
            device.stream.clone_htod(&checkpoint.spec.latent_mean)?,
        );
        let mut blocks = Vec::with_capacity(spec.num_blocks);
        for i in 0..spec.num_blocks {
            let p = format!("blocks.{i}");
            let linear = |name: &str, out, input| {
                Linear::bind(&half, &device, &format!("{p}.{name}"), [out, input])
            };
            let parameter = |name: &str| ptr(&float[&format!("{p}.{name}")], &device);
            blocks.push(Block {
                qkv: linear("self_attn.to_qkv", 3 * h, h)?,
                self_out: linear("self_attn.to_out", h, h)?,
                cross_q: linear("cross_attn.to_q", h, h)?,
                cross_kv: linear("cross_attn.to_kv", 2 * h, spec.cond_channels)?,
                cross_out: linear("cross_attn.to_out", h, h)?,
                fc1: linear("mlp.mlp.0", 4 * h, h)?,
                fc2: linear("mlp.mlp.2", h, 4 * h)?,
                projection: None,
                norm_weight: parameter("norm2.weight"),
                norm_bias: parameter("norm2.bias"),
                modulation: parameter("modulation"),
                gamma: [
                    parameter("self_attn.q_rms_norm.gamma"),
                    parameter("self_attn.k_rms_norm.gamma"),
                    0,
                    0,
                ],
            });
        }
        let input = Linear::bind(&float, &device, "input_layer", [256, spec.in_channels])?;
        let output = Linear::bind(&float, &device, "out_layer", [spec.out_channels, 256])?;
        let time = [
            Linear::bind(&float, &device, "t_embedder.mlp.0", [h, 256])?,
            Linear::bind(&float, &device, "t_embedder.mlp.2", [h, h])?,
            Linear::bind(&float, &device, "adaLN_modulation.1", [6 * h, h])?,
        ];
        let phases = spatial_phases(&device, &kernels, &parent)?;
        let mut work = Work::new(&device, rows, &spec, context_rows)?;
        let flash = Flash::new_f16(
            device.stream.clone(),
            rows,
            22,
            22,
            96,
            Score {
                scale: 1.0 / 96f32.sqrt(),
                window_left: None,
                window_right: None,
            },
        )?;
        let cross = Flash::new_f16(
            device.stream.clone(),
            rows,
            22,
            22,
            96,
            Score {
                scale: 1.0 / 96f32.sqrt(),
                window_left: None,
                window_right: None,
            },
        )?;
        let mods = device.stream.alloc_zeros(steps * 6 * h)?;
        let time_embeddings = device.stream.alloc_zeros(steps * h)?;
        let sampler_bytes = count(&[io_rows, spec.in_channels, 6, 4])?
            .checked_add(8)
            .context("sampler bytes overflow")?;
        let conditioning_bytes = count(&[2, context_rows, spec.cond_channels, 2])?;
        let time_bytes = count(&[steps, 256 + 8 * h + 1, 4])?
            .checked_add((h + 128) * 4)
            .context("time workspace overflow")?;
        let payload_bytes = io_bytes
            .checked_add(sampler_bytes)
            .and_then(|n| n.checked_add(conditioning_bytes))
            .and_then(|n| n.checked_add(time_bytes))
            .context("flow payload bytes overflow")?;
        // Two constraints on the bytes left for the sparse IO: the operation limit minus what the open already
        // allocated, and the sensed available minus the physical reserve total/16.
        let operation_remaining = device.workspace_budget(free, used, budget, payload_bytes)?;
        let physical_remaining = device.workspace_budget(
            free,
            used,
            total,
            payload_bytes
                .checked_add(total / 16)
                .context("flow reserve bytes overflow")?,
        )?;
        let baseline_remaining = operation_remaining.min(physical_remaining);
        let io_shape = [io_rows, rows, h, 256];
        let baseline_partition = SparseFlowIo::gather_partition(io_shape, baseline_remaining)?;
        let cache_elements = count(&[2, spec.num_blocks, 2, context_rows, h])?;
        let cache_bytes = count(&[cache_elements, size_of::<f16>()])?;
        let retired_bytes = work.cross_kn.num_bytes() + work.cross_v.num_bytes();
        let growth = cache_bytes
            .checked_sub(retired_bytes)
            .context("context cache extent differs")?;
        let zero_context_bytes = count(&[context_rows, spec.cond_channels, size_of::<f32>()])?;
        let cache_peak_growth = growth
            .checked_add(zero_context_bytes)
            .context("context cache peak overflow")?;
        let (context_cache, remaining) = if SparseFlowIo::context_cache_fits(
            io_shape,
            baseline_remaining,
            cache_peak_growth,
        )? {
            work.cross_kn = device.stream.alloc_zeros(0)?;
            work.cross_v = device.stream.alloc_zeros(0)?;
            let cache = device.stream.alloc_zeros(cache_elements).with_context(|| {
                format!("F16 context cache allocation failed: need {cache_bytes} bytes, budget {budget}, initial free {free}, measured legacy bank allowance {baseline_remaining}")
            })?;
            let cache_payload = payload_bytes
                .checked_add(zero_context_bytes)
                .context("context cache payload bytes overflow")?;
            let cache_reserved = cache_payload
                .checked_add(total / 16)
                .context("context cache reserve bytes overflow")?;
            let remaining = device
                .workspace_budget(free, used, budget, cache_payload)?
                .min(device.workspace_budget(free, used, total, cache_reserved)?);
            ensure!(
                SparseFlowIo::gather_partition(io_shape, remaining)? == baseline_partition,
                "context cache allocation changed sparse partitions; baseline allowance {baseline_remaining}, actual {remaining}, cache {cache_bytes}"
            );
            (Some(cache), remaining)
        } else {
            (None, baseline_remaining)
        };
        let io = SparseFlowIo::new(
            &device,
            &sites,
            &parent,
            &inverse,
            (&half, &float),
            remaining,
        )?;
        let actual_partition = std::array::from_fn(|i| io.blocks[i / 2].conv[i % 2].tile);
        ensure!(
            actual_partition == baseline_partition,
            "constructed sparse partitions differ from setup"
        );
        device.workspace_budget(free, used, budget, sampler_bytes + conditioning_bytes)?;
        #[cfg(test)]
        {
            let gather_bytes = io.blocks[2].conv[0].workspace_bytes() - io.rows * 27 * 4;
            let work_bytes = work_bytes
                - if context_cache.is_some() {
                    retired_bytes
                } else {
                    0
                };
            println!(
                "SPARSE_FLOW_PLACEMENT published_bytes={} config_affine_bytes={} work_bytes={work_bytes} io_bytes={io_bytes} shared_gather_bytes={gather_bytes} sampler_bytes={sampler_bytes} conditioning_bytes={conditioning_bytes} device_reserve_bytes={} training_grid={} execution_grid={resolution} input_rows={io_rows} parent_rows={rows}",
                checkpoint.runtime_bytes,
                2 * spec.out_channels * 4,
                total / 16,
                checkpoint.spec.resolution
            );
            println!(
                "F16_CONTEXT_CACHE_PLAN enabled={} cache_bytes={} retired_work_bytes={} fixed_growth_bytes={} zero_context_reserve_bytes={} baseline_bank_allowance={baseline_remaining} actual_bank_allowance={remaining} partitions={actual_partition:?} input_rows={io_rows} parent_rows={rows} timing=false",
                context_cache.is_some(),
                context_cache.as_ref().map_or(0, CudaSlice::num_bytes),
                if context_cache.is_some() {
                    retired_bytes
                } else {
                    0
                },
                if context_cache.is_some() { growth } else { 0 },
                if context_cache.is_some() {
                    zero_context_bytes
                } else {
                    0
                }
            );
        }
        Ok(Self {
            origin: Rc::new(()),
            device,
            spec,
            rows,
            coordinates: coordinates.to_vec(),
            projection_grid: None,
            request: None,
            steps,
            _inner_weights: half,
            _f32: float,
            blocks,
            input,
            output,
            time,
            kernels,
            pixal_ops,
            blas,
            flash,
            cross: CrossAttention::F16(cross),
            work,
            context_cache,
            context_bindings: [None, None],
            #[cfg(test)]
            context_reference: false,
            #[cfg(test)]
            context_allowance: baseline_remaining,
            phases,
            mods,
            time_count: 0,
            io: Some(io),
            time_embeddings,
            normalization: None,
        })
    }
}
