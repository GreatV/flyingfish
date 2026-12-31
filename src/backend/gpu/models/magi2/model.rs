//! MAGI-2 layer weight loading, model forward orchestration, and shared work buffers.
use super::*;
use crate::format::tensors::convert_loaded_weight;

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

    pub(super) fn fill(
        checkpoint: &MappedCheckpoint,
        manifest: &TensorManifest,
        layer: usize,
        half: bool,
        align: usize,
    ) -> Result<HostLayer<AlignedBytes>> {
        let len = (layer_weight_bytes(manifest, layer) + 12).next_multiple_of(align);
        let mut bytes = AlignedBytes::new(len, align)?;
        let dst = bytes.as_mut();
        let mut spans = Vec::new();
        let mut at = 0;
        for (name, t) in layer_tables(manifest, layer) {
            let key = format!("block.layers.{layer}.{name}");
            let part = &mut dst[at..at + t.bytes];
            let src = checkpoint.tensor(&key)?.data();
            ensure!(src.len() == part.len(), "{key} size mismatch");
            for (from, to) in src
                .chunks(READ_SPAN_BYTES)
                .zip(part.chunks_mut(READ_SPAN_BYTES))
            {
                checkpoint
                    .read_mapped_range(&t.shard, from, to)
                    .with_context(|| format!("read {key}"))?;
            }
            convert_loaded_weight(&key, t.dtype, part, half)?;
            spans.push((name.to_owned(), at, t.bytes));
            at += t.bytes;
        }
        dst[at..at + 12].copy_from_slice(&[1.0f32.to_le_bytes(); 3].concat());
        spans.push(("mhc.scale".to_string(), at, 12));
        Ok(HostLayer { bytes, spans })
    }

    pub(super) fn register(rt: &Runtime, data: HostLayer<AlignedBytes>) -> Result<Home> {
        let HostLayer { bytes, spans } = data;
        // SAFETY: Registered owns the mapping through unregister.
        unsafe {
            cudarc::driver::sys::cuMemHostRegister_v2(bytes.as_ptr() as *mut _, bytes.len(), 0)
                .result()
                .context("register MAGI-2 layer")?
        };
        Ok(Home::Pinned(HostLayer {
            bytes: Registered(ManuallyDrop::new(bytes), rt.device.ctx.clone()),
            spans,
        }))
    }

    pub(super) fn read_tables(
        files: &LayerFiles,
        mut bytes: PinnedHostSlice<u8>,
        half: bool,
    ) -> Result<HostLayer> {
        let dst = bytes.as_mut_slice()?;
        let mut spans = Vec::with_capacity(files.len() + 1);
        let mut end = 0;
        for (name, t, file) in files {
            let align = file.alignment as usize;
            let at = t.file_offset(name, 0, t.bytes)?;
            ensure!(
                file.file_len().saturating_sub(at) >= t.bytes as u64,
                "{}: {name} extends past EOF",
                t.shard
            );
            let head = (at % file.alignment) as usize;
            let begin = at - head as u64;
            let base = end + dst[end..].as_ptr().align_offset(align);
            let width = (head + t.bytes).next_multiple_of(align);
            let window = dst
                .get_mut(base..base + width)
                .context("layer read exceeds pinned buffer")?;
            for (i, chunk) in window.chunks_mut(READ_SPAN_BYTES).enumerate() {
                let offset = begin + (i * READ_SPAN_BYTES) as u64;
                let len = (chunk.len() as u64).min(file.file_len().saturating_sub(offset));
                file.read_direct(offset, len, chunk)
                    .with_context(|| format!("{}: {name}", t.shard))?;
            }
            let start = base + head;
            end = start + t.bytes;
            convert_loaded_weight(name, t.dtype, &mut dst[start..end], half)?;
            spans.push((name.clone(), start, t.bytes));
        }
        dst.get_mut(end..end + 12)
            .context("no layer scale space")?
            .copy_from_slice(&[1.0f32.to_le_bytes(); 3].concat());
        spans.push(("mhc.scale".to_string(), end, 12));
        Ok(HostLayer { bytes, spans })
    }

    pub(super) fn resident(&self) -> Option<&Weights> {
        match &self.home {
            Home::Device(w) => Some(w.as_ref()),
            Home::Pinned(_) | Home::Disk(_) => None,
        }
    }

    pub(super) fn streamed(
        &self,
        spec: &Magi2Spec,
        s: &Arc<CudaStream>,
        arena: Arena,
        staged: Option<&HostLayer>,
    ) -> Result<Option<Weights>> {
        let (host, spans) = match &self.home {
            Home::Device(_) => return Ok(None),
            Home::Pinned(data) => (data.bytes.0.as_slice(), &data.spans),
            Home::Disk(_) => {
                let data = staged.context("missing prefetched layer")?;
                (data.bytes.as_slice()?, &data.spans)
            }
        };
        let lookup = |name: &str| -> Result<&[u8]> {
            let &(_, at, len) = spans
                .iter()
                .find(|(n, _, _)| n == name)
                .with_context(|| format!("no pinned table {name}"))?;
            Ok(&host[at..at + len])
        };
        let upload = Self::upload_weights(spec, self.index, &lookup, s, Some(arena));
        if staged.is_some() {
            s.synchronize()?;
        }
        Ok(Some(upload?))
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
        let p = format!("block.layers.{layer}");
        let home = match placement {
            Placement::Device => {
                use std::borrow::Cow;
                let mut tables = std::collections::BTreeMap::new();
                for (name, t) in layer_tables(manifest, layer) {
                    let key = format!("{p}.{name}");
                    let mut data = Cow::Borrowed(checkpoint.tensor(&key)?.data());
                    if rt.half && t.dtype == safetensors::Dtype::BF16 {
                        convert_loaded_weight(&key, t.dtype, data.to_mut(), true)?;
                    }
                    tables.insert(name, data);
                }
                tables.insert("mhc.scale", Cow::Owned([1.0f32.to_le_bytes(); 3].concat()));
                let s = &rt.device.stream;
                let lookup = |name: &str| {
                    tables
                        .get(name)
                        .map(AsRef::as_ref)
                        .with_context(|| format!("no host table {name}"))
                };
                let upload = Self::upload_weights(spec, layer, &lookup, s, None);
                let sync = s.synchronize();
                let weights = upload?;
                sync?;
                Home::Device(Box::new(weights))
            }
            Placement::Pinned => {
                let align = crate::experts::disk::directory_alignment(dir)? as usize;
                Self::register(
                    &rt,
                    Self::fill(checkpoint, manifest, layer, rt.half, align)?,
                )?
            }
            Placement::Disk => {
                let mut shards = std::collections::BTreeMap::new();
                let mut files = Vec::new();
                for (name, t) in layer_tables(manifest, layer) {
                    if !shards.contains_key(&t.shard) {
                        shards.insert(
                            &t.shard,
                            Arc::new(SpanReader::open(&dir.join(&t.shard), true)?),
                        );
                    }
                    files.push((name.to_owned(), t.clone(), shards[&t.shard].clone()));
                }
                Home::Disk(Arc::new(files))
            }
        };
        Self::assemble(rt, spec, manifest, dir, layer, home)
    }

    pub(super) fn assemble(
        rt: Rc<Runtime>,
        spec: &Magi2Spec,
        manifest: &TensorManifest,
        dir: &Path,
        layer: usize,
        home: Home,
    ) -> Result<Self> {
        let is_moe = spec.moe.layers.contains(&layer);
        let sets = spec.modalities(layer);
        let (streams, hidden) = (spec.streams, spec.hidden);
        let moe_mid = spec.moe_mid();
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
            let optin = crate::backend::gpu::optin_shared_bytes(&rt.device.ctx)?;
            if let Some((gu, dn)) = &rt.kernels.experts_sm80 {
                let need = EXPERT_SM80_SHARED + EXPERT_SM80_STATIC_SHARED;
                ensure!(
                    need <= optin,
                    "moe_head_expert_ffn_sm80 needs {need} shared bytes, the device allows {optin}"
                );
                let dyn_bytes = u32::try_from(EXPERT_SM80_SHARED)?;
                crate::backend::gpu::set_max_dynamic_shared_bytes(gu, dyn_bytes)?;
                crate::backend::gpu::set_max_dynamic_shared_bytes(dn, dyn_bytes)?;
            } else {
                let bytes = expert_shared_bytes();
                ensure!(
                    bytes <= optin,
                    "moe_head_expert_ffn_t32 needs {bytes} shared bytes, the device allows {optin}"
                );
                crate::backend::gpu::set_max_dynamic_shared_bytes(
                    &rt.kernels.experts,
                    u32::try_from(bytes)?,
                )?;
            }
        }
        let expert_sub = expert_sub_cap(&rt.device.info, moe.expert_ffn);
        Ok(Self {
            rt,
            home,
            experts: if is_moe {
                Some(ExpertFiles::open(
                    dir,
                    manifest,
                    &format!("block.layers.{layer}"),
                )?)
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
            expert_sub,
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
        let upload = |name: &str| -> Result<CudaSlice<f32>> {
            let bytes = checkpoint.tensor(name)?.data();
            ensure!(
                bytes.len().is_multiple_of(4),
                "{name}: misaligned F32 length"
            );
            // SAFETY: the upload initializes the entire slice before use.
            let mut out = unsafe { allocate(s, bytes.len() / 4)? };
            // SAFETY: the checkpoint lives through the stream synchronization.
            let copy = unsafe { htod_async(ptr_mut(&mut out, s), bytes, s) };
            let sync = s.synchronize();
            copy.with_context(|| format!("{name} upload"))?;
            sync?;
            Ok(out)
        };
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
        let expert_sub = expert_sub_cap(&rt.device.info, spec.moe.expert_ffn);
        Ok(Self {
            rt,
            dir: dir.to_owned(),
            manifest: Arc::new(manifest),
            checkpoint: Arc::new(checkpoint),
            spec,
            time_channels,
            embed,
            head,
            bands,
            expert_sub,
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
        let mut arena = Arena::new(&s, WorkShape::of(spec, self.expert_sub), start, bytes)
            .with_context(|| format!("MAGI-2 forward workspace {bytes} bytes"))?;
        let mut disks = layers
            .iter()
            .filter_map(|l| match &l.home {
                Home::Disk(files) => Some((l.index, files.clone())),
                _ => None,
            })
            .enumerate();
        let mut queue = VecDeque::new();
        let half = self.rt.half;
        let mut submit = |pool: &mut ExpertPool, buffer, queue: &mut VecDeque<_>| -> Result<()> {
            if let Some((seq, (i, files))) = disks.next() {
                let read = pool
                    .reader
                    .disk
                    .enqueue_layer(seq, move || Layer::read_tables(&files, buffer, half))?;
                queue.push_back((i, read));
            } else {
                pool.buffers.push(buffer);
            }
            Ok(())
        };
        for buffer in std::mem::take(&mut pool.buffers) {
            submit(pool, buffer, &mut queue)?;
        }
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
        let mut read_ahead = |layer: &Layer, pool: &mut ExpertPool| -> Result<_> {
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
            let data = if matches!(layer.home, Home::Disk(_)) {
                let (i, rx) = queue.pop_front().context("missing layer read")?;
                ensure!(
                    i == layer.index,
                    "unexpected layer {i}, expected {}",
                    layer.index
                );
                Some(rx.recv().context("layer reader lost")??)
            } else {
                None
            };
            let w = layer
                .streamed(spec, &upload, slot, data.as_ref())
                .with_context(|| format!("MAGI-2 layer {} upload", layer.index))?;
            if let Some(data) = data {
                submit(pool, data.bytes, &mut queue)?;
            }
            match w {
                Some(w) => Ok(Some((w, upload.record_event(None)?, begin))),
                None => Ok(None),
            }
        };
        let result = (|| -> Result<()> {
            let mut ahead = match layers.first() {
                Some(layer) => read_ahead(layer, pool)?,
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
                    ahead = read_ahead(layer, pool)?;
                }
                if let Some(done) = current {
                    upload.wait(&s.record_event(None)?)?;
                    drop(done);
                }
                if let Some(layer) = following.filter(|_| !overlap) {
                    ahead = read_ahead(layer, pool)?;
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
