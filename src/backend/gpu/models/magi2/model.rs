//! MAGI-2 layer weight loading, model forward orchestration, and shared work buffers.
use super::*;

impl Layer {
    /// Loads layer `layer` of checkpoint `dir` described by `config`, onto device `ordinal`.
    pub fn open(
        dir: &Path,
        config: &Path,
        layer: usize,
        ordinal: usize,
        runtime: &Path,
    ) -> Result<Self> {
        let spec = Magi2Spec::read(config)?;
        let checkpoint = MappedCheckpoint::open(dir)?;
        let manifest = checkpoint.magi2_manifest(&spec)?;
        Self::load(
            Runtime::new(ordinal, runtime)?,
            (&spec, &checkpoint, &manifest),
            dir,
            (layer, Placement::Device),
        )
    }

    /// Non-expert weights of layer `layer` as the device holds them, by name: FP16 below sm80
    /// when `half`, F32 norms/gates/sinks/mHC/routers and unit mHC scale `[1, 1, 1]`.
    fn host_tables(
        half: bool,
        (spec, checkpoint): (&Magi2Spec, &MappedCheckpoint),
        layer: usize,
    ) -> Result<Vec<(String, Vec<u8>)>> {
        let is_moe = spec.moe.layers.contains(&layer);
        let p = format!("block.layers.{layer}");
        let bytes = |name: &str| -> Result<Vec<u8>> {
            Ok(checkpoint.tensor(&format!("{p}.{name}"))?.data().to_vec())
        };
        let f32_bytes =
            |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let mut tables = Vec::new();
        let mut f32_names = vec![
            "attention.pre_norm.weight",
            "attention.linear_g.weight",
            "attention.q_norm.weight",
            "attention.k_norm.weight",
            "attention.sinks",
            "mlp.pre_norm.weight",
            "mhc_attn.proj.weight",
            "mhc_attn.bias",
            "mhc_mlp.proj.weight",
            "mhc_mlp.bias",
        ];
        let mut b16_names = vec![
            "attention.linear_qkv.weight",
            "attention.linear_proj.weight",
        ];
        if is_moe {
            f32_names.extend([
                "mlp.moe_mlp.router.weight",
                "mlp.moe_mlp.router.expert_bias",
            ]);
            b16_names.extend([
                "mlp.split_linear.weight",
                "mlp.merge_linear.weight",
                "mlp.shared_gate_up_proj.weight",
                "mlp.shared_down_proj.weight",
                "mlp.modality_gate_up_proj.weight",
                "mlp.modality_down_proj.weight",
            ]);
        } else {
            b16_names.extend(["mlp.gate_up_proj.weight", "mlp.down_proj.weight"]);
        }
        for name in f32_names {
            tables.push((name.to_string(), f32_bytes(&f32s(&bytes(name)?))));
        }
        for name in b16_names {
            let mut table = bf16s(&bytes(name)?);
            if half {
                crate::format::tensors::bf16_table_to_runtime_half(
                    &format!("{p}.{name}"),
                    &mut table,
                )?;
            }
            tables.push((
                name.to_string(),
                table
                    .iter()
                    .flat_map(|v| v.to_bits().to_le_bytes())
                    .collect(),
            ));
        }
        tables.push(("mhc.scale".to_string(), f32_bytes(&[1.0f32; 3])));
        Ok(tables)
    }

    pub(super) fn resident(&self) -> Option<&Weights> {
        match &self.home {
            Home::Device(w) => Some(w.as_ref()),
            Home::Pinned(..) | Home::Mapped => None,
        }
    }

    pub(super) fn streamed(
        &self,
        source: (&Magi2Spec, &MappedCheckpoint),
        s: &Arc<CudaStream>,
    ) -> Result<Option<Weights>> {
        let spec = source.0;
        match &self.home {
            Home::Device(_) => Ok(None),
            Home::Pinned(host, spans) => {
                let host = host.as_slice()?;
                let lookup = |name: &str| -> Result<&[u8]> {
                    let &(_, at, len) = spans
                        .iter()
                        .find(|(n, _, _)| n == name)
                        .with_context(|| format!("no pinned table {name}"))?;
                    Ok(&host[at..at + len])
                };
                Ok(Some(Self::upload_weights(spec, self.index, &lookup, s)?))
            }
            Home::Mapped => {
                let tables = Self::host_tables(self.rt.half, source, self.index)?;
                let lookup = |name: &str| table_named(&tables, name);
                let weights = Self::upload_weights(spec, self.index, &lookup, s)?;
                s.synchronize()?;
                Ok(Some(weights))
            }
        }
    }

    fn upload_weights<'t>(
        spec: &Magi2Spec,
        layer: usize,
        table: &dyn Fn(&str) -> Result<&'t [u8]>,
        s: &Arc<CudaStream>,
    ) -> Result<Weights> {
        fn upload<T: DeviceRepr>(
            bytes: &[u8],
            name: &str,
            s: &Arc<CudaStream>,
        ) -> Result<CudaSlice<T>> {
            let size = size_of::<T>();
            ensure!(
                !bytes.is_empty() && bytes.len().is_multiple_of(size),
                "{name}: {} host bytes are not whole values of {size}",
                bytes.len()
            );
            // SAFETY: the copy below writes every byte of the allocation before any read on `s`.
            let mut device = unsafe { s.alloc::<T>(bytes.len() / size)? };
            // SAFETY: `bytes` stays live and unchanged through the copy.
            unsafe { htod_async(ptr_mut(&mut device, s), bytes, s)? };
            Ok(device)
        }
        let f32_table = |name: &str| upload::<f32>(table(name)?, name, s);
        let b16_table = |name: &str| upload::<bf16>(table(name)?, name, s);
        let site = |name: &str| -> Result<MhcSite> {
            Ok(MhcSite {
                proj: f32_table(&format!("mhc_{name}.proj.weight"))?,
                bias: f32_table(&format!("mhc_{name}.bias"))?,
                scale: f32_table("mhc.scale")?,
            })
        };
        let sinks = f32_table("attention.sinks")?;
        ensure!(
            sinks.len() == spec.heads,
            "MAGI-2 attention sinks: {} logits for {} heads",
            sinks.len(),
            spec.heads
        );
        Ok(Weights {
            attention_norm: f32_table("attention.pre_norm.weight")?,
            linear_g: f32_table("attention.linear_g.weight")?,
            linear_qkv: b16_table("attention.linear_qkv.weight")?,
            linear_proj: b16_table("attention.linear_proj.weight")?,
            q_norm: f32_table("attention.q_norm.weight")?,
            k_norm: f32_table("attention.k_norm.weight")?,
            sinks,
            mlp_norm: f32_table("mlp.pre_norm.weight")?,
            mlp: if spec.moe.layers.contains(&layer) {
                Mlp::Moe(Box::new(MoeWeights {
                    split: b16_table("mlp.split_linear.weight")?,
                    merge: b16_table("mlp.merge_linear.weight")?,
                    shared_fc1: b16_table("mlp.shared_gate_up_proj.weight")?,
                    shared_fc2: b16_table("mlp.shared_down_proj.weight")?,
                    modality_fc1: b16_table("mlp.modality_gate_up_proj.weight")?,
                    modality_fc2: b16_table("mlp.modality_down_proj.weight")?,
                    gate: f32_table("mlp.moe_mlp.router.weight")?,
                    bias: f32_table("mlp.moe_mlp.router.expert_bias")?,
                }))
            } else {
                Mlp::Dense {
                    gate_up: b16_table("mlp.gate_up_proj.weight")?,
                    down: b16_table("mlp.down_proj.weight")?,
                }
            },
            sites: [site("attn")?, site("mlp")?],
        })
    }

    pub(super) fn load(
        rt: Rc<Runtime>,
        (spec, checkpoint, manifest): (&Magi2Spec, &MappedCheckpoint, &TensorManifest),
        dir: &Path,
        (layer, placement): (usize, Placement),
    ) -> Result<Self> {
        ensure!(
            layer < spec.layers,
            "MAGI-2 layer {layer} outside {} layers",
            spec.layers
        );
        let is_moe = spec.moe.layers.contains(&layer);
        let sets = spec.modalities(layer);
        let (streams, hidden) = (spec.streams, spec.hidden);
        let moe_mid = spec.moe_mid();
        let p = format!("block.layers.{layer}");
        let home = match placement {
            Placement::Device => {
                let tables = Self::host_tables(rt.half, (spec, checkpoint), layer)?;
                let s = &rt.device.stream;
                let lookup = |name: &str| table_named(&tables, name);
                let weights = Self::upload_weights(spec, layer, &lookup, s)?;
                s.synchronize()?;
                Home::Device(Box::new(weights))
            }
            Placement::Pinned => {
                let tables = Self::host_tables(rt.half, (spec, checkpoint), layer)?;
                let total = tables.iter().map(|(_, t)| t.len()).sum();
                let mut host = pinned_zeros::<u8>(&rt.device.ctx, total)?;
                let (mut spans, mut at) = (Vec::with_capacity(tables.len()), 0);
                let view = host.as_mut_slice()?;
                for (name, table) in tables {
                    view[at..at + table.len()].copy_from_slice(&table);
                    spans.push((name, at, table.len()));
                    at += table.len();
                }
                Home::Pinned(host, spans)
            }
            Placement::Mapped => Home::Mapped,
        };
        let moe = &spec.moe;
        ensure!(
            !is_moe
                || (moe.heads * EXPERT_WIDTH == moe_mid
                    && moe.expert_ffn.is_multiple_of(EXPERT_CHUNK)
                    && moe.shared_ffn == moe.modality_ffn
                    && moe.top_k <= 16
                    && moe.experts <= 256),
            "MAGI-2 MoE shape outside the kernels: mid={moe_mid}, {moe:?}"
        );
        if is_moe {
            let bytes = expert_shared_bytes();
            let optin = crate::backend::gpu::optin_shared_bytes(&rt.device.ctx)?;
            ensure!(
                bytes <= optin,
                "moe_head_expert_ffn_t32 needs {bytes} shared bytes, the device allows {optin}"
            );
            crate::backend::gpu::set_max_dynamic_shared_bytes(
                &rt.kernels.experts,
                u32::try_from(bytes)?,
            )?;
        }
        Ok(Self {
            rt,
            home,
            experts: if is_moe {
                Some(ExpertFiles::open(dir, manifest, &p)?)
            } else {
                None
            },
            index: layer,
            sets,
            streams,
            hidden,
            heads: spec.heads,
            kv_heads: spec.kv_heads,
            head_dim: spec.head_dim,
            ffn: if is_moe {
                moe.shared_ffn
            } else {
                spec.dense_ffn
            },
            moe_mid,
            rotary: spec.rotary_dim(),
            moe: spec.moe.clone(),
        })
    }
}

impl Model {
    /// Loads every layer and both adapters of checkpoint `dir` described by `config` onto
    /// `ordinal`.
    pub fn open(dir: &Path, config: &Path, ordinal: usize, runtime: &Path) -> Result<Self> {
        let spec = Magi2Spec::read(config)?;
        let time_channels = crate::models::magi2::read_time_channel_dim(config)?;
        let checkpoint = MappedCheckpoint::open(dir)?;
        let manifest = checkpoint.magi2_manifest(&spec)?;
        let rt = Runtime::new(ordinal, runtime)?;
        let placement = weight_placement(&rt, (&spec, &manifest), time_channels)?;
        let layers = (0..spec.layers)
            .map(|i| {
                Layer::load(
                    rt.clone(),
                    (&spec, &checkpoint, &manifest),
                    dir,
                    (i, placement),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let s = &rt.device.stream;
        let values = |name: &str| -> Result<Vec<f32>> { Ok(f32s(checkpoint.tensor(name)?.data())) };
        let upload = |name: &str| -> Result<CudaSlice<f32>> { Ok(s.clone_htod(&values(name)?)?) };
        let mut embed = Vec::with_capacity(MODALITIES);
        for m in ["video", "audio", "text"] {
            embed.push((
                upload(&format!("pre_adapter.{m}_embedder.weight"))?,
                upload(&format!("pre_adapter.{m}_embedder.bias"))?,
            ));
        }
        let mut head = Vec::with_capacity(2);
        for m in ["video", "audio"] {
            head.push(upload(&format!("post_adapter.final_linear_{m}.weight"))?);
        }
        let bands = crate::models::magi2::freq_bands(spec.rope_bands());
        let wide = spec.streams * spec.hidden;
        ensure!(
            bands.len() * 8 == spec.rotary_dim() && time_channels <= wide,
            "MAGI-2 adapters: {} RoPE bands, {time_channels} time channels",
            bands.len()
        );
        Ok(Self {
            rt,
            layers,
            checkpoint,
            spec,
            time_channels,
            embed,
            head,
            bands,
        })
    }

    fn layer_kinds(&self) -> Result<(&Layer, &Layer)> {
        let dense = self
            .layers
            .iter()
            .find(|l| l.experts.is_none())
            .context("MAGI-2 model has no dense layer")?;
        let moe = self
            .layers
            .iter()
            .find(|l| l.experts.is_some())
            .context("MAGI-2 model has no MoE layer")?;
        Ok((dense, moe))
    }

    fn reservation_bytes(&self, rows: [usize; 3]) -> usize {
        let streamed: Vec<bool> = self.layers.iter().map(|l| l.resident().is_none()).collect();
        let pair = streamed_pair_bytes(&self.spec, &streamed);
        forward_reservation_bytes(&self.spec, self.time_channels, rows, pair)
    }

    /// Expert pool sized beside a forward of `[video_rows, audio_rows, text_rows]` tokens.
    pub fn expert_pool(&self, rows: [usize; 3]) -> Result<ExpertPool> {
        let total: usize = rows.iter().sum();
        ensure!(total > 0, "MAGI-2 expert_pool requires at least one token");
        let (_, moe) = self.layer_kinds()?;
        let (free, _) = self.rt.device.ctx.mem_get_info()?;
        let keep = self.reservation_bytes(rows);
        ExpertPool::beside(moe, free, keep)
            .with_context(|| format!("MAGI-2 forward of {rows:?} rows"))
    }

    pub(super) fn pre_adapter(
        &self,
        s: &Arc<CudaStream>,
        sequences: &[Tokens],
        ranges: &[(usize, usize, usize)],
        owners: &[(usize, usize)],
        time: &[f32],
        rows: usize,
    ) -> Result<CudaSlice<bf16>> {
        let spec = &self.spec;
        let wide = spec.streams * spec.hidden;
        let ins = [spec.video_in, spec.audio_in, spec.text_in];
        let leading = s.clone_htod(&crate::models::magi2::time_embedding(
            time,
            self.time_channels,
        ))?;
        let adapted = s.alloc_zeros::<f32>(rows * wide)?;
        let mut state = s.alloc_zeros::<bf16>(rows * wide)?;
        let wide32 = u32::try_from(wide)?;
        for (&(row, len, m), &(owner, kind)) in ranges.iter().zip(owners) {
            let tokens = &sequences[owner];
            let features = [tokens.video, tokens.audio, tokens.text][kind];
            let input = u32::try_from(ins[m])?;
            let x = s.clone_htod(features)?;
            let n = u32::try_from(len)?;
            self.rt.blas.linear_f32(
                view(
                    &self.embed[m].0,
                    s,
                    0,
                    [wide32, input],
                    [u64::from(input), 1],
                )?,
                view(&x, s, 0, [n, input], [u64::from(input), 1])?,
                &mut TensorMut(view(
                    &adapted,
                    s,
                    row * wide,
                    [n, wide32],
                    [u64::from(wide32), 1],
                )?),
            )?;
            unsafe {
                s.launch_builder(&self.rt.kernels.adapter)
                    .arg(&(ptr(&adapted, s) + (row * wide * 4) as u64))
                    .arg(&ptr(&self.embed[m].1, s))
                    .arg(&(ptr(&leading, s) + (row * self.time_channels * 4) as u64))
                    .arg(&(ptr_mut(&mut state, s) + (row * wide * 2) as u64))
                    .arg(&(len as i64))
                    .arg(&i32::try_from(wide)?)
                    .arg(&i32::try_from(self.time_channels)?)
                    .launch(grid(len * wide)?)?;
            }
        }
        Ok(state)
    }

    pub(super) fn post_adapter(
        &self,
        s: &Arc<CudaStream>,
        state: &CudaSlice<bf16>,
        ranges: &[(usize, usize, usize)],
        owners: &[(usize, usize)],
        seq_count: usize,
        rows: usize,
    ) -> Result<Vec<Velocity>> {
        let spec = &self.spec;
        let wide = spec.streams * spec.hidden;
        let wide32 = u32::try_from(wide)?;
        let ins = [spec.video_in, spec.audio_in, spec.text_in];
        let mut normed = s.alloc_zeros::<f32>(rows * wide)?;
        let mut out: Vec<Velocity> = (0..seq_count)
            .map(|_| Velocity {
                video: Vec::new(),
                audio: Vec::new(),
            })
            .collect();
        let null_weight = 0u64;
        for (&(row, len, m), &(owner, kind)) in ranges.iter().zip(owners) {
            if kind >= self.head.len() {
                continue;
            }
            unsafe {
                s.launch_builder(&self.rt.kernels.norm)
                    .arg(&(ptr(state, s) + (row * wide * 2) as u64))
                    .arg(&(wide as i64))
                    .arg(&null_weight)
                    .arg(&(ptr_mut(&mut normed, s) + (row * wide * 4) as u64))
                    .arg(&(wide as i64))
                    .arg(&i32::try_from(wide)?)
                    .arg(&NORM_EPS)
                    .arg(&1i32)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(len)?, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            let output = u32::try_from(ins[m])?;
            let n = u32::try_from(len)?;
            let y = s.alloc_zeros::<f32>(len * ins[m])?;
            self.rt.blas.linear_f32(
                view(
                    &self.head[m],
                    s,
                    0,
                    [output, wide32],
                    [u64::from(wide32), 1],
                )?,
                view(&normed, s, row * wide, [n, wide32], [u64::from(wide32), 1])?,
                &mut TensorMut(view(&y, s, 0, [n, output], [u64::from(output), 1])?),
            )?;
            let values: Vec<f32> = s.clone_dtoh(&y)?;
            if m == 0 {
                out[owner].video = values;
            } else {
                out[owner].audio = values;
            }
        }
        Ok(out)
    }

    /// One forward over `sequences` packed in order; attention stays within each sequence and
    /// MoE layers read their experts through `pool`.
    pub fn forward(&self, sequences: &[Tokens], pool: &mut ExpertPool) -> Result<Vec<Velocity>> {
        let spec = &self.spec;
        let wide = spec.streams * spec.hidden;
        let ins = [spec.video_in, spec.audio_in, spec.text_in];
        let (mut ranges, mut owners, mut bounds) = (Vec::new(), Vec::new(), Vec::new());
        let (mut rope, mut time, mut start) = (Vec::new(), Vec::new(), 0usize);
        for (index, tokens) in sequences.iter().enumerate() {
            let features = [tokens.video, tokens.audio, tokens.text];
            let mut at = start;
            for (kind, values) in features.iter().enumerate() {
                let m = KIND_MODALITY[kind];
                ensure!(
                    values.len().is_multiple_of(ins[m]),
                    "sequence {index} modality {m}: {} values, not rows of {}",
                    values.len(),
                    ins[m]
                );
                let n = values.len() / ins[m];
                if n > 0 {
                    ranges.push((at, n, m));
                    owners.push((index, kind));
                    at += n;
                }
            }
            let len = at - start;
            ensure!(
                len > 0 && tokens.coords.len() == len * 10 && tokens.time.len() == len,
                "sequence {index}: {len} rows, {} coords, {} times",
                tokens.coords.len(),
                tokens.time.len()
            );
            bounds.push((start, len));
            rope.extend(crate::models::magi2::rope_table(
                tokens.coords,
                &self.bands,
            )?);
            time.extend_from_slice(tokens.time);
            start = at;
        }
        let rows = start;
        let s = self.rt.device.stream.clone();
        self.rt.prepare_faults(&s)?;
        let table = s.clone_htod(&rope)?;
        let mut state = self.pre_adapter(&s, sequences, &ranges, &owners, &time, rows)?;
        let mut next = s.alloc_zeros::<bf16>(rows * wide)?;
        let (dense, moe) = self.layer_kinds()?;
        let mut work = Work::shared(&s, rows, dense, moe)?;
        let upload = self.rt.device.upload.clone();
        let read_ahead = |layer: &Layer| -> Result<Option<(Weights, CudaEvent)>> {
            match layer.streamed((&self.spec, &self.checkpoint), &upload)? {
                Some(w) => Ok(Some((w, upload.record_event(None)?))),
                None => Ok(None),
            }
        };
        let mut ahead = match self.layers.first() {
            Some(layer) => read_ahead(layer)?,
            None => None,
        };
        for (i, layer) in self.layers.iter().enumerate() {
            let is_moe = layer.experts.is_some();
            let current = match ahead.take() {
                Some((w, ready)) => {
                    s.wait(&ready)?;
                    Some(w)
                }
                None => None,
            };
            let w = layer
                .resident()
                .or(current.as_ref())
                .context("MAGI-2 layer weights were not read")?;
            layer.step(
                &s,
                (&mut state, &mut next),
                &table,
                (&ranges, &bounds),
                if is_moe { Some(&mut *pool) } else { None },
                (w, &mut work),
            )?;
            if let Some(following) = self.layers.get(i + 1) {
                ahead = read_ahead(following)?;
            }
            if let Some(done) = current {
                upload.wait(&s.record_event(None)?)?;
                drop(done);
            }
        }
        drop((work, next));
        let out = self.post_adapter(&s, &state, &ranges, &owners, sequences.len(), rows)?;
        self.rt.finish_faults(&s, "MAGI-2 model")?;
        Ok(out)
    }
}

impl Work {
    fn shared(s: &Arc<CudaStream>, rows: usize, dense: &Layer, moe: &Layer) -> Result<Self> {
        ensure!(
            (
                dense.hidden,
                dense.streams,
                dense.heads,
                dense.kv_heads,
                dense.head_dim
            ) == (
                moe.hidden,
                moe.streams,
                moe.heads,
                moe.kv_heads,
                moe.head_dim
            ),
            "MAGI-2 dense and MoE layers differ in attention or stream shape"
        );
        let elements = rows.min(MLP_ROWS) * dense.ffn.max(moe.ffn);
        let mut work = Self::new(s, rows, moe)?;
        work.up = s.alloc_zeros(2 * elements)?;
        work.act = s.alloc_zeros(elements)?;
        Ok(work)
    }

    pub(super) fn shared_bytes(rows: usize, shape: WorkShape, page: usize) -> usize {
        let (h, n, heads, kv_heads, dim) = (
            shape.hidden,
            shape.streams,
            shape.heads,
            shape.kv_heads,
            shape.head_dim,
        );
        let moe = shape;
        let q = heads * dim;
        let kv_width = kv_heads * dim;
        let qkv = q + 2 * kv_width;
        let c = rows.min(MLP_ROWS);
        let elements = c * shape.dense_ffn.max(shape.ffn);
        let routes = rows * shape.route_heads * shape.top_k;
        let slots = shape.route_heads * shape.experts;
        let kv = (rows * kv_heads + rows) * dim * 2;
        let mid = shape.moe_mid;
        let (f32s, b16s, i32s) = (4, 2, 4);
        [
            rows * n * f32s,
            rows * n * f32s,
            rows * n * n * f32s,
            c * h * b16s,
            c * h * b16s,
            c * h * f32s,
            rows * heads * f32s,
            c * qkv * b16s,
            rows * q * b16s,
            kv,
            kv,
            rows * q * b16s,
            c * h * b16s,
            2 * elements * b16s,
            elements * b16s,
            rows * mid * b16s,
            c * 2 * moe.ffn * b16s,
            c * moe.ffn * b16s,
            c * h * b16s,
            c * h * b16s,
            rows * h * b16s,
            rows * mid * f32s,
            rows * mid * b16s,
            c * h * b16s,
            routes * i32s,
            routes * f32s,
            routes.div_ceil(CONTRIB_PASSES) * EXPERT_WIDTH * f32s,
            slots * i32s,
            slots * i32s,
            i32s,
            routes * i32s,
            routes * i32s,
            routes * i32s,
            routes * i32s,
        ]
        .iter()
        .map(|&bytes| bytes.div_ceil(page) * page)
        .sum()
    }

    pub(super) fn new(s: &Arc<CudaStream>, rows: usize, layer: &Layer) -> Result<Self> {
        let (h, n) = (layer.hidden, layer.streams);
        let q = layer.heads * layer.head_dim;
        let kv = layer.kv_heads * layer.head_dim;
        let qkv = q + 2 * kv;
        let c = rows.min(MLP_ROWS);
        let mid = layer.moe_mid;
        Ok(Self {
            rows,
            pre: s.alloc_zeros(rows * n)?,
            post: s.alloc_zeros(rows * n)?,
            comb: s.alloc_zeros(rows * n * n)?,
            collapsed: s.alloc_zeros(c * h)?,
            normed: s.alloc_zeros(c * h)?,
            normed_f32: s.alloc_zeros(c * h)?,
            gate: s.alloc_zeros(rows * layer.heads)?,
            qkv: s.alloc_zeros(c * qkv)?,
            q: s.alloc_zeros(rows * q)?,
            k: s.alloc_zeros((rows * layer.kv_heads + rows) * layer.head_dim)?,
            v: s.alloc_zeros((rows * layer.kv_heads + rows) * layer.head_dim)?,
            attention: s.alloc_zeros(rows * q)?,
            out: s.alloc_zeros(c * h)?,
            up: s.alloc_zeros(c * 2 * layer.ffn)?,
            act: s.alloc_zeros(c * layer.ffn)?,
            moe: match layer.experts {
                None => None,
                Some(_) => {
                    let routes = rows * layer.moe.heads * layer.moe.top_k;
                    Some(MoeWork {
                        input: s.alloc_zeros(rows * mid)?,
                        up: s.alloc_zeros(c * 2 * layer.ffn)?,
                        act: s.alloc_zeros(c * layer.ffn)?,
                        shared: s.alloc_zeros(c * h)?,
                        modal: s.alloc_zeros(c * h)?,
                        side: s.alloc_zeros(rows * h)?,
                        routed_acc: s.alloc_zeros(rows * mid)?,
                        routed: s.alloc_zeros(rows * mid)?,
                        merged: s.alloc_zeros(c * h)?,
                        ids: s.alloc_zeros(routes)?,
                        probs: s.alloc_zeros(routes)?,
                        contrib: s.alloc_zeros(routes.div_ceil(CONTRIB_PASSES) * EXPERT_WIDTH)?,
                        counts: s.alloc_zeros(layer.moe.heads * layer.moe.experts)?,
                        fill: s.alloc_zeros(layer.moe.heads * layer.moe.experts)?,
                        fault: s.alloc_zeros(1)?,
                        token: s.alloc_zeros(routes)?,
                        row: s.alloc_zeros(routes)?,
                        order: s.alloc_zeros(routes)?,
                        place: s.alloc_zeros(routes)?,
                    })
                }
            },
        })
    }
}
