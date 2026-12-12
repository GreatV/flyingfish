use super::*;

pub(super) fn validate_conditioning_origin(origin: &Rc<()>, flow: &Rc<()>) -> Result<()> {
    ensure!(
        Rc::ptr_eq(origin, flow),
        "conditioning originates from another flow"
    );
    Ok(())
}

pub(super) fn conditioning_cache_slot(
    bindings: &[Option<Rc<()>>; 2],
    identity: &Rc<()>,
) -> Result<usize> {
    bindings
        .iter()
        .position(|binding| {
            binding
                .as_ref()
                .is_some_and(|key| Rc::ptr_eq(key, identity))
        })
        .context("conditioning has no prepared context cache binding")
}

pub(super) fn context_cache_offsets(
    geometry: [usize; 3],
    slot: usize,
    block: usize,
) -> Result<[usize; 2]> {
    let [blocks, rows, channels] = geometry;
    ensure!(
        blocks > 0 && rows > 0 && channels > 0 && slot < 2 && block < blocks,
        "context cache index exceeds geometry"
    );
    let plane = rows
        .checked_mul(channels)
        .context("context cache plane overflow")?;
    let pair = plane
        .checked_mul(2)
        .context("context cache pair overflow")?;
    blocks
        .checked_mul(2)
        .and_then(|n| n.checked_mul(pair))
        .context("context cache capacity overflow")?;
    let first = (slot * blocks + block) * pair;
    Ok([first, first + plane])
}

pub(crate) fn validate_projection_binding(
    origins: [&Rc<()>; 2],
    coordinates: [&[[i32; 3]]; 2],
    shapes: [crate::backend::PixalConditioningShape; 2],
    views: [&[crate::backend::ProjectionCamera]; 2],
) -> Result<()> {
    validate_conditioning_origin(origins[0], origins[1])?;
    ensure!(
        coordinates[0] == coordinates[1],
        "projected coordinate order differs"
    );
    ensure!(shapes[0] == shapes[1], "projected stage/grid differs");
    ensure!(
        !views[0].is_empty() && views[0] == views[1],
        "projected camera/view mapping differs"
    );
    Ok(())
}

pub struct Conditioning<T: FlowElement = bf16> {
    pub(super) origin: Rc<()>,
    pub(super) identity: Rc<()>,
    pub(super) global: CudaSlice<T>,
    pub(super) projected: CudaSlice<T>,
    pub(super) concat: Option<CudaSlice<f32>>,
}
pub struct Flow<T: FlowElement = bf16> {
    pub(super) origin: Rc<()>,
    pub(super) device: Device,
    pub(super) spec: FlowSpec,
    pub(super) rows: usize,
    pub(super) coordinates: Vec<[i32; 3]>,
    pub(super) projection_grid: Option<u32>,
    pub(super) request: Option<Rc<()>>,
    pub(super) steps: usize,
    pub(super) _inner_weights: FlowWeights<T>,
    pub(super) _f32: FlowWeights<f32>,
    pub(super) blocks: Vec<Block<T>>,
    pub(super) input: Linear<f32>,
    pub(super) output: Linear<f32>,
    pub(super) time: [Linear<f32>; 3],
    pub(super) kernels: Kernels,
    pub(super) pixal_ops: PixalOps,
    pub(super) blas: Blas,
    pub(super) flash: Flash,
    pub(super) cross: CrossAttention,
    pub(super) work: Work<T>,
    pub(super) context_cache: Option<CudaSlice<T>>,
    pub(super) context_bindings: [Option<Rc<()>>; 2],
    #[cfg(test)]
    pub(super) context_reference: bool,
    #[cfg(test)]
    pub(super) context_allowance: usize,
    pub(super) phases: CudaSlice<f32>,
    pub(super) mods: CudaSlice<T>,
    pub(super) time_count: usize,
    pub(super) io: Option<SparseFlowIo>,
    pub(super) time_embeddings: CudaSlice<T>,
    pub(super) normalization: Option<[[Vec<f32>; 2]; 2]>,
}

impl Flow<bf16> {
    pub(super) fn live_bytes(
        spec: &FlowSpec,
        rows: usize,
        steps: usize,
        time_width: usize,
    ) -> Result<[usize; 3]> {
        let h = spec.model_channels;
        let condition_bytes = (if spec.texture() { 2usize } else { 4usize })
            .checked_mul(5 * spec.cond_channels + rows * spec.projection_width())
            .and_then(|n| {
                n.checked_add(if spec.texture() {
                    4 * (rows + 2) * spec.out_channels
                } else {
                    0
                })
            })
            .context("flow conditioning bytes overflow")?;
        let sampler_bytes = rows
            .checked_mul(spec.out_channels)
            .and_then(|n| n.checked_mul((if spec.texture() { 3 } else { 8 }) * size_of::<f32>()))
            .and_then(|n| n.checked_add(8))
            .context("flow sampler bytes overflow")?;
        let time_bytes = size_of::<f32>() * (steps * (time_width + 8 * h + 1) + h + time_width / 2);
        Ok([condition_bytes, sampler_bytes, time_bytes])
    }
    pub(super) fn planned_bytes(
        checkpoint: &FlowCheckpoint,
        rows: usize,
        steps: usize,
    ) -> Result<usize> {
        let spec = &checkpoint.spec;
        let h = spec.model_channels;
        let dim = h / spec.num_heads;
        let tensors = checkpoint.mapped.component_tensors()?;
        let time_width = tensors["t_embedder.mlp.0.weight"].shape[1];
        let live = Self::live_bytes(spec, rows, steps, time_width)?;
        [
            checkpoint.runtime_bytes,
            Work::<bf16>::planned_bytes(rows, spec, 5)?,
            if spec.sparse() { rows * dim * 4 } else { 0 },
            steps * 6 * h * size_of::<bf16>(),
            rows * spec.num_heads * 4,
            F32Attention::required_bytes([
                spec.num_heads as u32,
                u32::try_from(rows)?,
                5,
                dim as u32,
                dim as u32,
            ])?,
            live[0],
            live[1],
            live[2],
            (5 * spec.cond_channels + rows * spec.projection_width()) * 4,
        ]
        .into_iter()
        .try_fold(0usize, |n, v| {
            n.checked_add(v).context("flow peak bytes overflow")
        })
    }
    pub fn open(
        device: &Device,
        dir: &Path,
        stem: &str,
        runtime: &Path,
        geometry: (&[[i32; 3]], u32),
        request: &Rc<()>,
        budget: usize,
    ) -> Result<Self> {
        let (coordinates, grid_side) = geometry;
        let checkpoint = FlowCheckpoint::open(dir, stem)?;
        let spec = checkpoint.spec.clone();
        let pipeline = dir
            .parent()
            .context("checkpoint directory lacks model root")?
            .join(if stem.ends_with("_mv") {
                "pipeline_mv.json"
            } else {
                "pipeline.json"
            });
        let pipeline: serde_json::Value = serde_json::from_slice(&std::fs::read(pipeline)?)?;
        let sampler = &pipeline["args"][if spec.texture() {
            "tex_slat_sampler"
        } else if spec.sparse() {
            "shape_slat_sampler"
        } else {
            "sparse_structure_sampler"
        }];
        let parameters = &sampler["params"];
        let steps = usize::try_from(
            parameters["steps"]
                .as_u64()
                .context("sampler steps missing")?,
        )?;
        ensure!(
            sampler["name"] == "FlowEulerGuidanceIntervalSampler"
                && sampler["args"]["sigma_min"] == 1e-5
                && steps == 12
                && parameters["guidance_strength"] == if spec.texture() { 1.0 } else { 7.5 }
                && parameters["guidance_interval"]
                    == serde_json::json!([0.6, if spec.texture() { 0.9 } else { 1.0 }])
                && parameters["guidance_rescale"]
                    == if spec.texture() {
                        0.0
                    } else if spec.sparse() {
                        0.5
                    } else {
                        0.7
                    }
                && parameters["rescale_t"] == if spec.sparse() { 3.0 } else { 5.0 },
            "unsupported published flow sampler contract"
        );
        let normalization = if spec.texture() {
            let read = |name: &str| -> Result<[Vec<f32>; 2]> {
                let value = &pipeline["args"][name];
                let mean: Vec<f32> = serde_json::from_value(value["mean"].clone())?;
                let std: Vec<f32> = serde_json::from_value(value["std"].clone())?;
                ensure!(
                    mean.len() == spec.out_channels
                        && std.len() == mean.len()
                        && mean.iter().all(|x| x.is_finite())
                        && std.iter().all(|x| x.is_finite() && *x > 0.0),
                    "invalid latent normalization"
                );
                Ok([mean, std])
            };
            Some([
                read("shape_slat_normalization")?,
                read("tex_slat_normalization")?,
            ])
        } else {
            None
        };
        let rows = coordinates.len();
        ensure!(
            rows > 0 && rows <= i32::MAX as usize / (3 * spec.model_channels),
            "flow row extent overflow"
        );
        ensure!(
            matches!(grid_side, 16 | 32 | 64 | 72 | 80 | 88 | 96)
                && coordinates
                    .iter()
                    .flatten()
                    .all(|&v| v >= 0 && v < grid_side as i32),
            "flow coordinates outside projection grid"
        );
        ensure!(
            coordinates
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                == rows,
            "duplicate flow coordinates"
        );
        if !spec.sparse() {
            ensure!(
                grid_side == 16
                    && rows == 4096
                    && coordinates
                        .iter()
                        .enumerate()
                        .all(|(i, p)| *p
                            == [(i / 256) as i32, ((i / 16) % 16) as i32, (i % 16) as i32]),
                "SS coordinates must be the published 16^3 grid order"
            );
        }
        let device = device.clone();
        let (free, total) = device.ctx.mem_get_info()?;
        let used = device.memory_used()?;
        ensure!(
            budget > 0 && budget <= total,
            "invalid admitted flow device budget"
        );
        let kernels = Kernels::load::<bf16>(&device, &spec)?;
        let pixal_ops = PixalOps::load(&device)?;
        let ops = Ops::new(&device.ctx)?;
        let mut blas = Blas::new(
            &device,
            &ops,
            runtime,
            Rc::new(Closure::new(true, "Pixal3D flow".into())),
        )?;
        let mut bf = BTreeMap::new();
        let mut fp = BTreeMap::new();
        let tensors = checkpoint.mapped.component_tensors()?;
        for (name, (_, use_bf16)) in spec.inventory() {
            let bytes = tensors[&name].data;
            if use_bf16 {
                let values: Vec<_> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| bf16::from_f32(f32::from_le_bytes(*b)))
                    .collect();
                ensure!(
                    values.iter().all(|v| v.is_finite()),
                    "non-finite weight: {name}"
                );
                bf.insert(name, device.stream.clone_htod(&values)?);
            } else {
                let values: Vec<_> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                ensure!(
                    values.iter().all(|v| v.is_finite()),
                    "non-finite weight: {name}"
                );
                fp.insert(name, device.stream.clone_htod(&values)?);
            }
        }
        let mut blocks = Vec::new();
        let h = spec.model_channels;
        for i in 0..spec.num_blocks {
            let p = format!("blocks.{i}");
            let linear = |name: &str, output, input| {
                Linear::bind(&bf, &device, &format!("{p}.{name}"), [output, input])
            };
            let weight = |name: &str| ptr(&fp[&format!("{p}.{name}")], &device);
            let b = Block {
                qkv: linear("self_attn.to_qkv", 3 * h, h)?,
                self_out: linear("self_attn.to_out", h, h)?,
                cross_q: linear("cross_attn.cross_attn_block.to_q", h, h)?,
                cross_kv: linear(
                    "cross_attn.cross_attn_block.to_kv",
                    2 * h,
                    spec.cond_channels,
                )?,
                cross_out: linear("cross_attn.cross_attn_block.to_out", h, h)?,
                projection: Some(linear(
                    "cross_attn.proj_linear",
                    h,
                    spec.projection_width(),
                )?),
                fc1: linear("mlp.mlp.0", spec.feed_forward_width(), h)?,
                fc2: linear("mlp.mlp.2", h, spec.feed_forward_width())?,
                norm_weight: weight("norm2.weight"),
                norm_bias: weight("norm2.bias"),
                modulation: weight("modulation"),
                gamma: [
                    weight("self_attn.q_rms_norm.gamma"),
                    weight("self_attn.k_rms_norm.gamma"),
                    weight("cross_attn.cross_attn_block.q_rms_norm.gamma"),
                    weight("cross_attn.cross_attn_block.k_rms_norm.gamma"),
                ],
            };
            for l in [
                b.qkv,
                b.self_out,
                b.cross_q,
                b.cross_out,
                b.projection.context("projection missing")?,
                b.fc1,
                b.fc2,
            ] {
                l.prepare(&mut blas, rows)?;
            }
            b.cross_kv.prepare(&mut blas, 5)?;
            blocks.push(b);
        }
        let input = Linear::bind(&fp, &device, "input_layer", [h, spec.in_channels])?;
        let output = Linear::bind(&fp, &device, "out_layer", [spec.out_channels, h])?;
        let time = [
            Linear::bind(
                &fp,
                &device,
                "t_embedder.mlp.0",
                [h, tensors["t_embedder.mlp.0.weight"].shape[1]],
            )?,
            Linear::bind(&fp, &device, "t_embedder.mlp.2", [h, h])?,
            Linear::bind(&fp, &device, "adaLN_modulation.1", [6 * h, h])?,
        ];
        let heads = spec.num_heads;
        let dim = h / heads;
        let phases = if spec.sparse() {
            let values: Vec<_> = coordinates
                .iter()
                .flat_map(|p| p.iter().map(|&x| x as f32))
                .collect();
            let points = device.stream.clone_htod(&values)?;
            let freqs: Vec<f32> = (0..dim / 2)
                .map(|i| {
                    if i >= 3 * (dim / 6) {
                        0.0
                    } else {
                        1.0 / 10000f32.powf((i % (dim / 6)) as f32 / (dim / 6) as f32)
                    }
                })
                .collect();
            let freqs = device.stream.clone_htod(&freqs)?;
            let phase = device.stream.alloc_zeros(rows * dim)?;
            unsafe {
                device
                    .stream
                    .launch_builder(&kernels.phases)
                    .arg(&points)
                    .arg(&freqs)
                    .arg(&(rows as i32))
                    .arg(&1i32)
                    .arg(&(dim as i32))
                    .arg(&phase)
                    .launch(flat(rows * dim / 2))?;
            }
            phase
        } else {
            fp.remove("rope_phases").context("SS phases missing")?
        };
        let work = Work::new(&device, rows, &spec, 5)?;
        let flash = Flash::new(device.stream.clone(), rows, heads, heads, dim)?;
        let mods = device.stream.alloc_zeros(steps * 6 * h)?;
        let [condition_bytes, sampler_bytes, time_bytes] =
            Self::live_bytes(&spec, rows, steps, time[0].weight.shape[1] as usize)?;
        let live_bytes = condition_bytes
            .checked_add(sampler_bytes)
            .and_then(|n| n.checked_add(time_bytes))
            .context("flow live bytes overflow")?;
        let cross_budget = device.workspace_budget(free, used, budget, live_bytes)?;
        let cross = F32Attention::new(
            device.stream.clone(),
            [heads as u32, rows as u32, 5, dim as u32, dim as u32],
            cross_budget,
        )?;
        device.workspace_budget(free, used, budget, live_bytes)?;
        if spec.texture() {
            eprintln!(
                "{}",
                serde_json::json!({"texture_setup": {"rows":rows,"runtime_weight_bytes":checkpoint.runtime_bytes,"work_bytes":work.bytes(),"phase_bytes":phases.num_bytes(),"modulation_bytes":mods.num_bytes(),"self_attention_lse_bytes":flash.lse.len()*size_of::<f32>(),"cross_attention_workspace_bytes":cross.workspace_bytes(),"quadratic_score_bytes":0,"conditioning_bound_bytes":condition_bytes,"sampler_bound_bytes":sampler_bytes,"time_bound_bytes":time_bytes,"free_before_bytes":free,"free_after_bytes":device.ctx.mem_get_info()?.0}})
            );
        }
        Ok(Self {
            origin: Rc::new(()),
            device: device.clone(),
            spec,
            rows,
            coordinates: coordinates.to_vec(),
            projection_grid: Some(grid_side),
            request: Some(request.clone()),
            steps,
            _inner_weights: bf,
            _f32: fp,
            blocks,
            input,
            output,
            time,
            kernels,
            pixal_ops,
            blas,
            flash,
            cross: CrossAttention::F32(cross),
            work,
            context_cache: None,
            context_bindings: [None, None],
            #[cfg(test)]
            context_reference: false,
            #[cfg(test)]
            context_allowance: 0,
            phases,
            mods,
            time_count: 0,
            io: None,
            time_embeddings: device.stream.alloc_zeros(0)?,
            normalization,
        })
    }
}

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
                    values.iter().all(|x| x.is_finite()),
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
    pub(super) fn set_times(&mut self, times: &[f32]) -> Result<()> {
        ensure!(
            !times.is_empty() && times.len() <= self.steps && times.iter().all(|x| x.is_finite()),
            "invalid flow time setup"
        );
        let d = &self.device;
        let batch = begin_fp16_batch(T::HALF && d.info.arch.fp16_stored_half(), &d.stream)?;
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
    pub(super) fn prepare_contexts(&mut self, contexts: &[&Conditioning<T>]) -> Result<()> {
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
            T::HALF && self.device.info.arch.fp16_stored_half(),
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
    pub(super) fn context_slot(&self, condition: &Conditioning<T>) -> Result<Option<usize>> {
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
        let cast = |values: &[f32]| -> Result<_> {
            let values: Vec<_> = values.iter().map(|&v| T::from_f32(v)).collect();
            ensure!(
                values.iter().all(|x| T::finite(*x)),
                "conditioning overflows flow element type"
            );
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
        wait_input(&self.device, input)?;
        let mut output = self.device.stream.alloc_zeros(input.len())?;
        let mut launch = || -> Result<()> {
            unsafe {
                self.device
                    .stream
                    .launch_builder(if T::HALF {
                        &self.pixal_ops.downcast_f16
                    } else {
                        &self.pixal_ops.downcast_bf16
                    })
                    .arg(input)
                    .arg(&mut output)
                    .arg(&u32::try_from(input.len())?)
                    .launch(flat(input.len()))?;
            }
            Ok(())
        };
        if T::HALF {
            run_fp16_fault(&self.pixal_ops.vision_fault, &self.device.stream, launch)?;
        } else {
            launch()?;
        }
        Ok(output)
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
    pub(super) fn block<const CONTROL: bool>(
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
        unsafe {
            d.stream
                .launch_builder(&k.add_mod)
                .arg(&modulation)
                .arg(&b.modulation)
                .arg(&bm)
                .arg(&((6 * h) as u64))
                .arg(&((6 * h) as u32))
                .launch(flat(6 * h))?;
        }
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
            for (kernel, data) in [(&k.rope, q), (&k.rope_hm, kn)] {
                unsafe {
                    d.stream
                        .launch_builder(kernel)
                        .arg(&data)
                        .arg(&self.phases)
                        .arg(&(n as i32))
                        .arg(&(heads as i32))
                        .arg(&(dim as i32))
                        .arg(&(dim as i32))
                        .launch(flat(n * heads * dim / 2))?;
                }
            }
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
            let launch = || unsafe {
                d.stream
                    .launch_builder(&k.gelu)
                    .arg(&self.work.ff)
                    .arg(&self.work.ff)
                    .arg(&(n as u32))
                    .arg(&1u32)
                    .arg(&(ff as u32))
                    .arg(&(ff as u64))
                    .arg(&0u64)
                    .arg(&1u64)
                    .arg(&(ff as u64))
                    .arg(&0u64)
                    .arg(&1u64)
                    .arg(&1i32)
                    .launch(grid((n * ff).div_ceil(256).min(65535), 256))?;
                Ok(())
            };
            if T::HALF {
                run_fp16_fault(&k.q38_fault, &d.stream, launch)?;
            } else {
                launch()?;
            }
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
        if T::HALF {
            run_fp16_fault(&self.kernels.modulate_fault, &self.device.stream, launch)
        } else {
            launch()
        }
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
        if T::HALF {
            run_fp16_fault(&self.kernels.modulate_fault, &self.device.stream, launch)
        } else {
            launch()
        }
    }
    pub(super) fn forward(
        &mut self,
        input: &CudaSlice<f32>,
        time: usize,
        conditioning: &Conditioning<T>,
        output: &mut CudaSlice<f32>,
    ) -> Result<()> {
        self.forward_observe(input, time, conditioning, output, |_, _| Ok(()))
    }
    pub(super) fn forward_observe(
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
            T::HALF && self.device.info.arch.fp16_stored_half(),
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

pub(crate) struct Sampler {
    pub(crate) state: CudaSlice<f32>,
    pub(crate) positive: CudaSlice<f32>,
    pub(crate) negative: Option<CudaSlice<f32>>,
    pub(super) velocity: CudaSlice<f32>,
    pub(super) x0: Option<CudaSlice<f32>>,
    pub(super) positive_x0: Option<CudaSlice<f32>>,
    pub(super) std: Option<CudaSlice<f32>>,
    pub(super) guided: CudaFunction,
    pub(super) convert: CudaFunction,
    pub(super) std_kernel: CudaFunction,
    pub(super) rescale: CudaFunction,
    pub(super) euler: CudaFunction,
}
impl Sampler {
    pub(crate) fn new(d: &Device, noise: &[f32], guided: bool) -> Result<Self> {
        ensure!(
            noise.len() > 1 && noise.iter().all(|x| x.is_finite()),
            "invalid flow noise"
        );
        Self::from_state(d, d.stream.clone_htod(noise)?, guided)
    }
    pub(super) fn from_state(d: &Device, state: CudaSlice<f32>, guided: bool) -> Result<Self> {
        let count = state.len();
        ensure!(count > 1, "invalid flow state extent");
        wait_input(d, &state)?;
        let common = cubin::module(&d.ctx, "q38_common")?;
        let flow = cubin::module(&d.ctx, "flow")?;
        let guided_buffer = |n| -> Result<Option<CudaSlice<f32>>> {
            if guided {
                Ok(Some(d.stream.alloc_zeros(n)?))
            } else {
                Ok(None)
            }
        };
        Ok(Self {
            state,
            positive: d.stream.alloc_zeros(count)?,
            negative: guided_buffer(count)?,
            velocity: d.stream.alloc_zeros(count)?,
            x0: guided_buffer(count)?,
            positive_x0: guided_buffer(count)?,
            std: guided_buffer(2)?,
            guided: common.load_function("guided_euler_f32")?,
            convert: flow.load_function("flow_x0_f32")?,
            std_kernel: cubin::module(&d.ctx, "norm")?.load_function("sample_std_f32")?,
            rescale: flow.load_function("flow_rescale_f32")?,
            euler: flow.load_function("euler_blend_f32")?,
        })
    }
    pub(super) fn convert(
        &self,
        d: &Device,
        input: u64,
        output: u64,
        t: f64,
        inverse: bool,
    ) -> Result<()> {
        let alpha = (1.0f64 - 1e-5) as f32;
        let beta = (1e-5 + (1.0 - 1e-5) * t) as f32;
        unsafe {
            d.stream
                .launch_builder(&self.convert)
                .arg(&self.state)
                .arg(&input)
                .arg(&output)
                .arg(&(self.state.len() as u64))
                .arg(&alpha)
                .arg(&beta)
                .arg(&(inverse as i32))
                .launch(flat(self.state.len()))?;
        }
        Ok(())
    }
    pub(crate) fn step(&mut self, d: &Device, t: f64, next: f64, sparse: bool) -> Result<()> {
        ensure!(
            t.is_finite() && next.is_finite() && next >= 0.0 && next < t && t <= 1.0,
            "invalid Euler time pair"
        );
        let count = self.state.len();
        if let Some(negative) = self.negative.as_ref().filter(|_| (0.6..=1.0).contains(&t)) {
            let x0 = self.x0.as_ref().context("CFG x0 buffer missing")?;
            let positive_x0 = self
                .positive_x0
                .as_ref()
                .context("CFG positive x0 buffer missing")?;
            let std = self.std.as_ref().context("CFG std buffer missing")?;
            unsafe {
                d.stream
                    .launch_builder(&self.guided)
                    .arg(&0u64)
                    .arg(&self.positive)
                    .arg(negative)
                    .arg(&7.5f32)
                    .arg(&0f32)
                    .arg(&(count as i64))
                    .arg(&1i32)
                    .arg(&self.velocity)
                    .launch(flat(count))?;
            }
            self.convert(d, ptr(&self.positive, d), ptr(positive_x0, d), t, false)?;
            self.convert(d, ptr(&self.velocity, d), ptr(x0, d), t, false)?;
            for (i, input) in [positive_x0, x0].into_iter().enumerate() {
                let output = ptr(std, d) + (i * 4) as u64;
                unsafe {
                    d.stream
                        .launch_builder(&self.std_kernel)
                        .arg(input)
                        .arg(&output)
                        .arg(&(count as u64))
                        .arg(&(sparse as i32))
                        .launch(grid(1, 256))?;
                }
            }
            let std_pos = ptr(std, d);
            let std_cfg = std_pos + 4;
            unsafe {
                d.stream
                    .launch_builder(&self.rescale)
                    .arg(x0)
                    .arg(&std_pos)
                    .arg(&std_cfg)
                    .arg(&(count as u64))
                    .arg(&(if sparse { 0.5f32 } else { 0.7f32 }))
                    .launch(flat(count))?;
            }
            self.convert(d, ptr(x0, d), ptr(&self.velocity, d), t, true)?;
        } else {
            d.stream.memcpy_dtod(&self.positive, &mut self.velocity)?;
        }
        unsafe {
            d.stream
                .launch_builder(&self.euler)
                .arg(&self.state)
                .arg(&self.velocity)
                .arg(&(count as u64))
                .arg(&(-(t - next) as f32))
                .arg(&0f32)
                .arg(&1f32)
                .launch(flat(count))?;
        }
        Ok(())
    }
}

pub(crate) fn schedule(sparse: bool, steps: usize) -> Vec<f64> {
    let scale = if sparse { 3.0 } else { 5.0 };
    (0..=steps)
        .map(|i| {
            let t = if i == steps {
                0.0
            } else {
                1.0 + i as f64 * (-1.0 / steps as f64)
            };
            scale * t / (1.0 + (scale - 1.0) * t)
        })
        .collect()
}
impl Flow<bf16> {
    pub fn sample(
        &mut self,
        noise: &[f32],
        positive: &Conditioning,
        negative: Option<&Conditioning>,
    ) -> Result<Vec<f32>> {
        ensure!(noise.iter().all(|x| x.is_finite()), "non-finite flow noise");
        let noise = self.device.stream.clone_htod(noise)?;
        let state = self.sample_state(noise, positive, negative)?;
        Ok(self.device.stream.clone_dtoh(&state)?)
    }
    pub fn sample_device(
        &mut self,
        noise: CudaSlice<f32>,
        positive: &Conditioning,
        negative: Option<&Conditioning>,
    ) -> Result<CudaSlice<f32>> {
        finite_copy(
            &self.device,
            &self.pixal_ops.copy_finite_f32,
            &noise,
            &noise,
        )?;
        self.sample_state(noise, positive, negative)
    }
    pub(super) fn sample_state(
        &mut self,
        noise: CudaSlice<f32>,
        positive: &Conditioning,
        negative: Option<&Conditioning>,
    ) -> Result<CudaSlice<f32>> {
        validate_conditioning_origin(&positive.origin, &self.origin)?;
        ensure!(
            negative.is_none() == self.spec.texture(),
            "sampler conditioning branch mismatch"
        );
        if let Some(negative) = negative {
            validate_conditioning_origin(&negative.origin, &self.origin)?;
        }
        ensure!(
            noise.len() == self.rows * self.spec.out_channels,
            "noise extent differs from flow geometry"
        );
        let times = schedule(self.spec.sparse(), self.steps);
        let model_times: Vec<_> = times[..self.steps]
            .iter()
            .map(|t| (1000.0 * t) as f32)
            .collect();
        self.set_times(&model_times)?;
        let mut sampler = Sampler::from_state(&self.device, noise, !self.spec.texture())?;
        #[cfg(test)]
        let mut calls = [0usize; 2];
        for step in 0..self.steps {
            self.forward(&sampler.state, step, positive, &mut sampler.positive)?;
            #[cfg(test)]
            {
                calls[0] += 1;
            }
            if let Some(negative) = negative.filter(|_| (0.6..=1.0).contains(&times[step])) {
                self.forward(
                    &sampler.state,
                    step,
                    negative,
                    sampler.negative.as_mut().context("CFG buffer missing")?,
                )?;
                #[cfg(test)]
                {
                    calls[1] += 1;
                }
            }
            sampler.step(
                &self.device,
                times[step],
                times[step + 1],
                self.spec.sparse(),
            )?;
        }
        #[cfg(test)]
        flow_call_contract(&self.spec, calls)?;
        if let Some(normalization) = &self.normalization {
            #[cfg(test)]
            let normalized = self.device.stream.clone_dtoh(&sampler.state)?;
            channel_transform(
                &self.device,
                &self.pixal_ops,
                &mut sampler.state,
                [&normalization[1][0], &normalization[1][1]],
                false,
            )?;
            #[cfg(test)]
            transform_contract(
                &self.device,
                &normalized,
                &sampler.state,
                [&normalization[1][0], &normalization[1][1]],
            )?;
        }
        Ok(sampler.state)
    }
}
