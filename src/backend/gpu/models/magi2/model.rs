//! MAGI-2 layer weight loading, model forward orchestration, and shared work buffers.
use super::*;

pub(super) fn finish_stage(device: &Device) -> Result<()> {
    device.ctx.synchronize()?;
    trim(device)
}

pub(super) fn trim(device: &Device) -> Result<()> {
    device.stream.synchronize()?;
    use cudarc::driver::sys;
    let mut pool = std::ptr::null_mut();
    unsafe {
        sys::cuDeviceGetDefaultMemPool(&mut pool, device.ctx.cu_device()).result()?;
        sys::cuMemPoolTrimTo(pool, 0).result()?;
    }
    Ok(())
}

fn reserved_memory(device: &Device, reset: bool) -> Result<(u64, u64)> {
    use cudarc::driver::sys::{self, CUmemPool_attribute::*};
    let ctx = &device.ctx;
    let mut pool = std::ptr::null_mut();
    let mut reserved = 0u64;
    let mut peak = 0u64;
    unsafe {
        sys::cuDeviceGetDefaultMemPool(&mut pool, ctx.cu_device()).result()?;
        if reset {
            sys::cuMemPoolSetAttribute(
                pool,
                CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH,
                (&mut peak as *mut u64).cast(),
            )
            .result()?;
        }
        sys::cuMemPoolGetAttribute(
            pool,
            CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
            (&mut reserved as *mut u64).cast(),
        )
        .result()?;
        sys::cuMemPoolGetAttribute(
            pool,
            CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH,
            (&mut peak as *mut u64).cast(),
        )
        .result()?;
    }
    Ok((reserved, peak))
}

fn trace_memory(device: &Device, phase: &str, layer: Option<usize>) -> Result<()> {
    if !crate::backend::diagnostics_enabled() {
        return Ok(());
    }
    let ctx = &device.ctx;
    let (free, total) = ctx.mem_get_info()?;
    let (reserved, peak) = reserved_memory(device, phase == "pre_adapter")?;
    let used = crate::backend::gpu::default_mem_pool_used(ctx)?;
    #[cfg(test)]
    tests::measure(phase, free, used, reserved, peak);
    eprintln!(
        "{}",
        serde_json::json!({"magi2_memory":{"phase":phase,"layer":layer,"free":free,"total":total,"reserved":reserved,"used":used,"peak":peak}})
    );
    Ok(())
}

impl Layer {
    /// Loads layer `layer` of checkpoint `dir` (`dir/config.json`) onto device `ordinal`.
    pub fn open(dir: &Path, layer: usize, ordinal: usize, runtime: &Path) -> Result<Self> {
        let spec = Magi2Spec::read(dir)?;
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
        arena: Arena,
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
                Ok(Some(Self::upload_weights(
                    spec,
                    self.index,
                    &lookup,
                    s,
                    Some(arena),
                )?))
            }
            Home::Mapped => {
                let tables = Self::host_tables(self.rt.half, source, self.index)?;
                let lookup = |name: &str| table_named(&tables, name);
                let upload = Self::upload_weights(spec, self.index, &lookup, s, Some(arena));
                let sync = s.synchronize();
                let weights = upload?;
                sync?;
                Ok(Some(weights))
            }
        }
    }

    fn upload_weights<'t>(
        spec: &Magi2Spec,
        layer: usize,
        table: &dyn Fn(&str) -> Result<&'t [u8]>,
        s: &Arc<CudaStream>,
        arena: Option<Arena>,
    ) -> Result<Weights> {
        let arena = RefCell::new(arena);
        fn upload<T: DeviceRepr>(
            bytes: &[u8],
            name: &str,
            s: &Arc<CudaStream>,
            arena: &RefCell<Option<Arena>>,
        ) -> Result<Span<T>> {
            let size = size_of::<T>();
            ensure!(
                !bytes.is_empty() && bytes.len().is_multiple_of(size),
                "{name}: {} host bytes are not whole values of {size}",
                bytes.len()
            );
            // SAFETY: the copy below writes every byte of the allocation before any read on `s`.
            let mut device = match arena.borrow_mut().as_mut() {
                Some(slot) => slot.take::<T>(s, bytes.len() / size)?,
                None => Span(
                    ManuallyDrop::new(unsafe { allocate::<T>(s, bytes.len() / size)? }),
                    None,
                ),
            };
            // SAFETY: `bytes` stays live and unchanged through the copy.
            unsafe { htod_async(ptr_mut(&mut device, s), bytes, s) }
                .with_context(|| format!("{name} upload {} bytes", bytes.len()))?;
            Ok(device)
        }
        let f32_table = |name: &str| upload::<f32>(table(name)?, name, s, &arena);
        let b16_table = |name: &str| upload::<bf16>(table(name)?, name, s, &arena);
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
                let upload = Self::upload_weights(spec, layer, &lookup, s, None);
                let sync = s.synchronize();
                let weights = upload?;
                sync?;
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
            upload_bytes: streamed_layer_bytes(spec, layer, ALIGN),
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
    /// Maps the checkpoint and uploads both adapters.
    pub fn open(dir: &Path, ordinal: usize, runtime: &Path) -> Result<Self> {
        let spec = Magi2Spec::read(dir)?;
        let time_channels = crate::models::magi2::SamplerConfig::OFFICIAL.time_channels;
        let checkpoint = MappedCheckpoint::open(dir)?;
        let manifest = checkpoint.magi2_manifest(&spec)?;
        let rt = Runtime::new(ordinal, runtime)?;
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
            dir: dir.to_owned(),
            manifest,
            checkpoint,
            spec,
            time_channels,
            embed,
            head,
            bands,
        })
    }

    pub(super) fn pre_adapter(
        &self,
        arena: &mut Arena,
        sequences: &[Tokens],
        ranges: &[(usize, usize, usize)],
        owners: &[(usize, usize)],
        time: &[f32],
        chunk: usize,
    ) -> Result<Span<bf16>> {
        let s = &self.rt.device.stream;
        let spec = &self.spec;
        let wide = spec.streams * spec.hidden;
        let ins = [spec.video_in, spec.audio_in, spec.text_in];
        let rows = time.len();
        let mut state = arena.take::<bf16>(s, rows * wide)?;
        let mut part = arena.clone();
        let leading = part.copy(
            s,
            &crate::models::magi2::time_embedding(time, self.time_channels),
        )?;
        let adapted = part.take::<f32>(s, chunk.min(rows) * wide)?;
        let wide32 = u32::try_from(wide)?;
        for (&(row, len, m), &(owner, kind)) in ranges.iter().zip(owners) {
            let tokens = &sequences[owner];
            let features = [
                tokens.video,
                tokens.audio,
                tokens.text,
                tokens.ref_audios,
                tokens.ref_visuals,
            ][kind];
            let input = u32::try_from(ins[m])?;
            let x = part.clone().copy(s, features)?;
            let chunk = len.div_ceil(len.div_ceil(chunk));
            for first in (0..len).step_by(chunk) {
                let row = row + first;
                let len = (len - first).min(chunk);
                let n = u32::try_from(len)?;
                self.rt.blas.linear_f32(
                    view(
                        &self.embed[m].0,
                        s,
                        0,
                        [wide32, input],
                        [u64::from(input), 1],
                    )?,
                    view(&x, s, first * ins[m], [n, input], [u64::from(input), 1])?,
                    &mut TensorMut(view(&adapted, s, 0, [n, wide32], [u64::from(wide32), 1])?),
                )?;
                unsafe {
                    s.launch_builder(&self.rt.kernels.adapter)
                        .arg(&ptr(&adapted, s))
                        .arg(&ptr(&self.embed[m].1, s))
                        .arg(&(ptr(&leading, s) + (row * self.time_channels * 4) as u64))
                        .arg(&(ptr_mut(&mut state, s) + (row * wide * 2) as u64))
                        .arg(&(len as i64))
                        .arg(&i32::try_from(wide)?)
                        .arg(&i32::try_from(self.time_channels)?)
                        .launch(grid(len * wide)?)?;
                }
            }
        }
        Ok(state)
    }

    pub(super) fn post_adapter(
        &self,
        mut arena: Arena,
        state: &CudaSlice<bf16>,
        ranges: &[(usize, usize, usize)],
        owners: &[(usize, usize)],
        seq_count: usize,
        chunk: usize,
    ) -> Result<Vec<Velocity>> {
        let spec = &self.spec;
        let wide = spec.streams * spec.hidden;
        let wide32 = u32::try_from(wide)?;
        let ins = [spec.video_in, spec.audio_in, spec.text_in];
        let s = &self.rt.device.stream;
        let mut normed = arena.take::<f32>(s, chunk.min(state.len() / wide) * wide)?;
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
            let mut y = arena.clone().take::<f32>(s, len * ins[m])?;
            for first in (0..len).step_by(chunk) {
                let row = row + first;
                let len = (len - first).min(chunk);
                unsafe {
                    s.launch_builder(&self.rt.kernels.norm)
                        .arg(&(ptr(state, s) + (row * wide * 2) as u64))
                        .arg(&(wide as i64))
                        .arg(&null_weight)
                        .arg(&ptr_mut(&mut normed, s))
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

                ensure!(
                    self.head[m].len() == wide * ins[m],
                    "MAGI-2 head {m} shape mismatch"
                );
                unsafe {
                    s.launch_builder(&self.rt.kernels.ordered)
                        .arg(&ptr(&normed, s))
                        .arg(&ptr(&self.head[m], s))
                        .arg(&null_weight)
                        .arg(&(ptr_mut(&mut y, s) + (first * ins[m] * 4) as u64))
                        .arg(&n)
                        .arg(&output)
                        .arg(&wide32)
                        .launch(LaunchConfig {
                            grid_dim: (output.div_ceil(64), n.div_ceil(16), 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                }
            }
            let values: Vec<f32> = s.clone_dtoh(&*y)?;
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
        let ins = [spec.video_in, spec.audio_in, spec.text_in];
        let (mut ranges, mut owners, mut bounds) = (Vec::new(), Vec::new(), Vec::new());
        let (mut rope, mut time, mut start) = (Vec::new(), Vec::new(), 0usize);
        let mut counts = [0; 3];
        for (index, tokens) in sequences.iter().enumerate() {
            let features = [
                tokens.video,
                tokens.audio,
                tokens.text,
                tokens.ref_audios,
                tokens.ref_visuals,
            ];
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
                counts[m] += n;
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
        let layers = pool.layers.clone();
        ensure!(
            layers.len() == spec.layers && Rc::ptr_eq(&pool.rt, &self.rt),
            "expert pool belongs to another model"
        );
        ensure!(
            pool.admitted == counts,
            "MAGI-2 rows {counts:?} differ from plan {:?}",
            pool.admitted
        );
        let device = &self.rt.device;
        let s = device.stream.clone();
        let (bytes, streamed) = pool.workspace;
        trim(device)?;
        trace_memory(device, "pre_adapter", None)?;
        let mut arena = Arena::new(&s, WorkShape::of(spec), start, bytes)
            .with_context(|| format!("MAGI-2 forward workspace {bytes} bytes"))?;
        pool.start().context("MAGI-2 expert staging")?;
        let rows = start;
        self.rt.prepare_faults(&s)?;
        let mut state = self
            .pre_adapter(&mut arena, sequences, &ranges, &owners, &time, MLP_ROWS)
            .context("MAGI-2 pre_adapter")?;
        let upload = self.rt.device.upload.clone();
        upload.wait(&s.record_event(None)?)?;
        trace_memory(&self.rt.device, "workspace", None)?;
        let post = arena.clone();
        let mut weights = arena.clone();
        weights.start = weights
            .end
            .checked_sub(streamed as u64)
            .filter(|&v| v >= arena.start)
            .context("weight extent")?;
        arena.end = weights.start;
        let table = arena.copy(&s, &rope)?;
        let mut work = Work::new(&s, rows, spec.hidden, spec.streams, pool.blocks, arena)?;
        let trace = crate::backend::diagnostics_enabled();
        let mark = || s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT));
        let mut dense_wait = Vec::new();
        let read_ahead = |layer: &Layer| -> Result<_> {
            trace_memory(&self.rt.device, "layer", Some(layer.index))?;
            let begin = (trace && layer.experts.is_none() && layer.resident().is_none())
                .then(mark)
                .transpose()?;
            let mut slot = weights.clone();
            if layer.resident().is_none() {
                let len = layer.upload_bytes as u64;
                ensure!(
                    len <= slot.end - slot.start,
                    "MAGI-2 layer {} needs {len} bytes",
                    layer.index
                );
                if layer.experts.is_some() && layer.index % 2 == 1 {
                    slot.start = slot.end - len;
                }
                slot.end = slot.start + len;
            }
            match layer
                .streamed((&self.spec, &self.checkpoint), &upload, slot)
                .with_context(|| format!("MAGI-2 layer {} upload", layer.index))?
            {
                Some(w) => Ok(Some((w, upload.record_event(None)?, begin))),
                None => Ok(None),
            }
        };
        let result = (|| -> Result<()> {
            let mut ahead = match layers.first() {
                Some(layer) => read_ahead(layer)?,
                None => None,
            };
            for (i, layer) in layers.iter().enumerate() {
                let is_moe = layer.experts.is_some();
                let current = match ahead.take() {
                    Some((w, ready, begin)) => {
                        s.wait(&ready)?;
                        if let Some(start) = begin {
                            dense_wait.push((i, Some((start, mark()?))));
                        }
                        Some(w)
                    }
                    None => {
                        if trace && !is_moe {
                            dense_wait.push((i, None));
                        }
                        None
                    }
                };
                let w = layer
                    .resident()
                    .or(current.as_ref())
                    .context("MAGI-2 layer weights were not read")?;
                layer
                    .step(
                        &s,
                        &mut state,
                        &table,
                        (&ranges, &bounds),
                        if is_moe { Some(&mut *pool) } else { None },
                        (w, &mut work),
                    )
                    .with_context(|| format!("MAGI-2 layer {i}"))?;
                let following = layers.get(i + 1);
                let overlap = is_moe && following.is_some_and(|l| l.experts.is_some());
                if let Some(layer) = following.filter(|_| overlap) {
                    ahead = read_ahead(layer)?;
                }
                if let Some(done) = current {
                    upload.wait(&s.record_event(None)?)?;
                    drop(done);
                }
                if let Some(layer) = following.filter(|_| !overlap) {
                    ahead = read_ahead(layer)?;
                }
            }
            pool.finish()
        })();
        s.wait(&upload.record_event(None)?)?;
        result?;
        drop((work, table));
        trace_memory(&self.rt.device, "post_adapter", None)?;
        let out = self
            .post_adapter(post, &state, &ranges, &owners, sequences.len(), MLP_ROWS)
            .context("MAGI-2 post_adapter")?;
        self.rt.finish_faults(&s, "MAGI-2 model")?;
        trace_memory(&self.rt.device, "complete", None)?;
        drop((weights, state));
        device.ctx.check_err()?;
        for (layer, interval) in dense_wait {
            let ms = match interval {
                Some((begin, end)) => begin.elapsed_ms(&end)?,
                None => 0.0,
            };
            eprintln!(
                "{}",
                serde_json::json!({"dense_layer":layer,"weight_wait_ms":ms})
            );
        }
        Ok(out)
    }
}

impl Work {
    pub(super) fn new(
        s: &Arc<CudaStream>,
        rows: usize,
        hidden: usize,
        n: usize,
        blocks: Blocks,
        mut arena: Arena,
    ) -> Result<Self> {
        let block = rows.min(MLP_ROWS) * hidden;
        Ok(Self {
            rows,
            blocks,
            pre: arena.take(s, rows * n)?,
            post: arena.take(s, rows * n)?,
            comb: arena.take(s, rows * n * n)?,
            collapsed: arena.take(s, block)?,
            normed: arena.take(s, block)?,
            out: arena.take(s, block)?,
            scratch: arena,
        })
    }
}
