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
        let fp16_store = device.info.arch.fp16_stored_half();
        let mut bf = BTreeMap::new();
        let mut fp = BTreeMap::new();
        let tensors = checkpoint.mapped.component_tensors()?;
        for (name, (_, use_bf16)) in spec.inventory() {
            let bytes = tensors[&name].data;
            if use_bf16 {
                let values = encode_flow_bf16_bytes(&name, bytes, fp16_store)?;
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

mod fp16;
mod generic;
mod sampler;

#[cfg(test)]
pub(super) use generic::downcast_f32_to_flow;
pub(crate) use sampler::{Sampler, schedule};
