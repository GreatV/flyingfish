pub(crate) mod syn;
use crate::backend::gpu::CudaFunction;
use crate::backend::gpu::CudaGraph;
use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::Device;
use crate::backend::gpu::DevicePtr;
use crate::backend::gpu::LaunchConfig;
use crate::backend::gpu::PinnedHostSlice;
use crate::backend::gpu::PushKernelArg;
#[cfg(feature = "cuda")]
use crate::backend::gpu::calibrate::closure::Closure;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::contracts::view;
use crate::backend::gpu::copy::dtod_raw;
use crate::backend::gpu::copy::dtoh_async;
use crate::backend::gpu::copy::pinned_zeros;
use crate::backend::gpu::cubin;
use crate::backend::gpu::ops::attention::flash::Flash;
use crate::backend::gpu::ops::attention::flash::Shape;
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::common::Ops;
use crate::backend::gpu::ops::linear::LinearWeightRef;
use crate::backend::gpu::weights::Loader;
use crate::backend::gpu::weights::WeightCatalog;
use crate::backend::gpu::weights::checkpoint_mapped;
use crate::models::music3::ArCheckpoint;
use crate::plan::op_contract::ExecutionPhase;
use anyhow::{Context, Result, ensure};
use half::bf16;
#[cfg(feature = "cuda")]
use std::rc::Rc;
use std::{collections::BTreeMap, path::Path};

struct Layer {
    norm: [u64; 2],
    q_norm: u64,
    k_norm: u64,
    matrices: [Tensor<bf16, 2>; 7],
    cache: Vec<(CudaSlice<bf16>, CudaSlice<bf16>)>,
}

struct Work {
    hidden: CudaSlice<bf16>,
    normalized: CudaSlice<bf16>,
    q: CudaSlice<bf16>,
    k: CudaSlice<bf16>,
    v: CudaSlice<bf16>,
    q_norm: CudaSlice<bf16>,
    k_norm: CudaSlice<bf16>,
    attention: CudaSlice<bf16>,
    projected: CudaSlice<bf16>,
    gate: CudaSlice<bf16>,
    up: CudaSlice<bf16>,
    activated: CudaSlice<bf16>,
    branch_q: CudaSlice<bf16>,
    branch_out: CudaSlice<bf16>,
    last: CudaSlice<bf16>,
    logits: CudaSlice<bf16>,
    ids: CudaSlice<u32>,
}

struct Kernels {
    norm: CudaFunction,
    residual: CudaFunction,
    silu: CudaFunction,
    embed: CudaFunction,
    rotary: CudaFunction,
    code_embed: CudaFunction,
    feedback: CudaFunction,
    policy: CudaFunction,
    draw: CudaFunction,
    rotary_device: CudaFunction,
    advance: CudaFunction,
}

struct Policy {
    probabilities: CudaSlice<f32>,
    scratch: CudaSlice<f32>,
    thresholds: CudaSlice<f32>,
    keep: CudaSlice<u8>,
    codes: CudaSlice<u32>,
    counter_base: CudaSlice<u64>,
    history: CudaSlice<i32>,
    features: CudaSlice<bf16>,
    host_features: PinnedHostSlice<bf16>,
}

impl Policy {
    fn new(d: &Device) -> Result<Self> {
        Ok(Self {
            probabilities: d.stream.alloc_zeros(200000)?,
            scratch: d.stream.alloc_zeros(2 * 16385)?,
            thresholds: d.stream.alloc_zeros(2)?,
            keep: d.stream.alloc_zeros(200000)?,
            codes: d.stream.alloc_zeros(8)?,
            counter_base: d.stream.alloc_zeros(1)?,
            history: d.stream.alloc_zeros(200000)?,
            features: d.stream.alloc_zeros(32768)?,
            host_features: pinned_zeros(&d.ctx, 32768)?,
        })
    }
}

struct Depth {
    _weights: BTreeMap<String, CudaSlice<bf16>>,
    projection: Tensor<bf16, 2>,
    heads: Vec<Tensor<bf16, 2>>,
    embeddings: u64,
    norm: u64,
    positions: u64,
    layers: Vec<Layer>,
    sequence: CudaSlice<bf16>,
    outputs: CudaSlice<bf16>,
    last: CudaSlice<bf16>,
    logits: CudaSlice<bf16>,
    flash: Flash,
    position: usize,
}

impl Depth {
    fn load(ar: &ArCheckpoint, d: &Device) -> Result<Self> {
        let (weights, _) = checkpoint_mapped(
            &ar.depth_weights,
            d,
            Some(&ar.depth_manifest),
            false,
            |loader| {
                ar.depth_manifest
                    .entries
                    .iter()
                    .map(|(name, entry)| {
                        Ok((
                            name.clone(),
                            loader.load(&[(name.clone(), entry.shape.clone())])?,
                        ))
                    })
                    .collect::<Result<BTreeMap<_, _>>>()
            },
        )?;
        let mut layers = Vec::new();
        for i in 0..4 {
            let p = format!("layers.{i}");
            let m = |name: &str, rows, cols| {
                matrix(&weights[&format!("{p}.{name}.weight")], d, rows, cols)
            };
            let mut cache = Vec::new();
            for _ in 0..2 {
                cache.push((
                    d.stream.alloc_zeros(16 * 4096)?,
                    d.stream.alloc_zeros(16 * 4096)?,
                ));
            }
            layers.push(Layer {
                norm: [
                    ptr(&weights[&format!("{p}.input_layernorm.weight")], d),
                    ptr(&weights[&format!("{p}.post_attention_layernorm.weight")], d),
                ],
                q_norm: 0,
                k_norm: 0,
                matrices: [
                    m("attn.to_q", 4096, 4096)?,
                    m("attn.to_k", 4096, 4096)?,
                    m("attn.to_v", 4096, 4096)?,
                    m("attn.to_out", 4096, 4096)?,
                    m("gate_proj", 6144, 4096)?,
                    m("up_proj", 6144, 4096)?,
                    m("down_proj", 4096, 6144)?,
                ],
                cache,
            });
        }
        Ok(Self {
            projection: matrix(&weights["projection.weight"], d, 4096, 4096)?,
            heads: (0..7)
                .map(|i| matrix(&weights[&format!("audio_heads.{i}.weight")], d, 1024, 4096))
                .collect::<Result<_>>()?,
            embeddings: ptr(&weights["audio_embeddings.weight"], d),
            norm: ptr(&weights["norm.weight"], d),
            positions: ptr(&weights["pos_embedding.weight"], d),
            _weights: weights,
            layers,
            sequence: d.stream.alloc_zeros(2 * 8 * 4096)?,
            outputs: d.stream.alloc_zeros(2 * 8 * 4096)?,
            last: d.stream.alloc_zeros(2 * 4096)?,
            logits: d.stream.alloc_zeros(2 * 1024)?,
            flash: Flash::new(d.stream.clone(), 8, 16, 16, 256)?,
            position: 0,
        })
    }
}

pub struct Runtime {
    device: Device,
    weights: WeightCatalog,
    layers: Vec<Layer>,
    blas: Blas,
    kernels: Kernels,
    work: Work,
    flash: Flash,
    table: CudaSlice<bf16>,
    chunk: usize,
    capacity: usize,
    position: usize,
    depth: Depth,
    policy: Policy,
    frames: usize,
    cursor: CudaSlice<i32>,
    graphs: Option<Graphs>,
    embeddings: u64,
    norm_weight: u64,
    head_weight: Tensor<bf16, 2>,
    initial_free: usize,
    admitted_bytes: usize,
}

struct Graphs {
    global: Vec<CudaGraph>,
    depth: Vec<CudaGraph>,
}

fn ptr<T: crate::backend::gpu::DeviceRepr>(value: &CudaSlice<T>, d: &Device) -> u64 {
    value.device_ptr(&d.stream).0
}

fn matrix(
    value: &CudaSlice<bf16>,
    d: &Device,
    rows: usize,
    width: usize,
) -> Result<Tensor<bf16, 2>> {
    view(
        value,
        &d.stream,
        0,
        [rows as u32, width as u32],
        [width as u64, 1],
    )
}

impl Work {
    fn new(d: &Device, chunk: usize) -> Result<Self> {
        let n = chunk * 2;
        let s = &d.stream;
        Ok(Self {
            hidden: s.alloc_zeros(n * 4096)?,
            normalized: s.alloc_zeros(n * 4096)?,
            q: s.alloc_zeros(n * 4096)?,
            k: s.alloc_zeros(n * 4096)?,
            v: s.alloc_zeros(n * 4096)?,
            q_norm: s.alloc_zeros(n * 4096)?,
            k_norm: s.alloc_zeros(n * 1024)?,
            attention: s.alloc_zeros(n * 4096)?,
            projected: s.alloc_zeros(n * 4096)?,
            gate: s.alloc_zeros(n * 12288)?,
            up: s.alloc_zeros(n * 12288)?,
            activated: s.alloc_zeros(n * 12288)?,
            branch_q: s.alloc_zeros(chunk * 4096)?,
            branch_out: s.alloc_zeros(chunk * 4096)?,
            last: s.alloc_zeros(2 * 4096)?,
            logits: s.alloc_zeros(2 * 200000)?,
            ids: s.alloc_zeros(n)?,
        })
    }
}

impl Runtime {
    pub fn load(
        model: &Path,
        runtime: &Path,
        prompt: usize,
        frames: usize,
        device_limit: usize,
        ordinal: usize,
    ) -> Result<Self> {
        let ar = ArCheckpoint::open(model)?;
        ensure!(
            (1..=5000).contains(&prompt) && (1..=9000).contains(&frames),
            "AR request capacity"
        );
        let capacity = prompt + frames;
        let device = Device::new(ordinal)?;
        ensure!(
            !device.info.arch.fp16_stored_half(),
            "Music3 AR requires native BF16 support; device architecture {} uses FP16 stored half",
            device.info.arch
        );
        let (free, total, _) = device.pool_memory()?;
        let initial_free = free;
        ensure!(
            device_limit > 0 && device_limit <= total,
            "AR admitted device budget"
        );
        let external_reserve = free.saturating_sub(device_limit);
        let free = free.min(device_limit);
        let host_bytes = frames * 32768 * 4 + 65536;
        let host_available = usize::try_from(crate::backend::setup::host_memory(Path::new("/"))?)?;
        ensure!(
            host_available >= host_bytes + (4 << 30),
            "AR feature handoff and host reserve exceed available memory"
        );
        let reserve = ar.depth_manifest.resident_bytes + capacity * 294912 + total / 16;
        ensure!(
            free > reserve + (512 << 20),
            "AR fixed state exceeds free device budget"
        );
        let chunk = ((free - reserve) / (16 << 20)).clamp(8, 32);
        let work = Work::new(&device, chunk)?;
        let policy = Policy::new(&device)?;
        let (ops, sample) =
            Ops::with_sample_module(&device.ctx, crate::model_spec::SwigluRounding::Twice)?;
        #[cfg(feature = "cuda")]
        let blas = Blas::new(
            &device,
            &ops,
            runtime,
            Rc::new(Closure::new(true, "Music3 AR".into())),
        )?;
        #[cfg(feature = "rocm")]
        let blas = {
            let mut blas = Blas::new(std::sync::Arc::clone(&device.stream))?;
            blas.set_runtime(runtime);
            blas
        };
        for rows in 1..=chunk {
            for (output, input) in [
                (4096, 4096),
                (1024, 4096),
                (12288, 4096),
                (4096, 12288),
                (200000, 4096),
                (6144, 4096),
                (4096, 6144),
            ] {
                blas.prepare_request_fixed((rows * 2) as u32, output, input)?;
            }
        }
        let mut caches = Vec::new();
        for _ in 0..36 {
            let mut branches = Vec::new();
            for _ in 0..2 {
                branches.push((
                    device.stream.alloc_zeros(capacity * 1024)?,
                    device.stream.alloc_zeros(capacity * 1024)?,
                ));
            }
            caches.push(branches);
        }
        let table = (0..capacity)
            .flat_map(|position| {
                (0..128).map(move |i| {
                    let frequency = 1.0f32 / 1e6f32.powf((2 * (i % 64)) as f32 / 128.0);
                    let angle = position as f32 * frequency;
                    bf16::from_f32(if i < 64 { angle.cos() } else { angle.sin() })
                })
            })
            .collect::<Vec<_>>();
        let table = device.stream.clone_htod(&table)?;
        let cursor = device.stream.alloc_zeros(1)?;
        let mut flash = Flash::new(device.stream.clone(), chunk, 32, 8, 128)?;
        flash.bind_position(&cursor, capacity)?;
        let depth = Depth::load(&ar, &device)?;
        let weights = WeightCatalog::load_dense(
            (&model.join("language_model"), runtime),
            &ar.language,
            &device,
            external_reserve,
            0,
            false,
            host_bytes,
        )?;
        let mut layers = Vec::new();
        for (index, cache) in caches.into_iter().enumerate() {
            let p = format!("model.layers.{index}");
            let m = |name: &str| weights.matrix(&device.stream, &format!("{p}.{name}.weight"));
            let v = |name: &str| -> Result<u64> {
                Ok(ptr(weights.bf16(&format!("{p}.{name}.weight"))?, &device))
            };
            layers.push(Layer {
                norm: [v("input_layernorm")?, v("post_attention_layernorm")?],
                q_norm: v("self_attn.q_norm")?,
                k_norm: v("self_attn.k_norm")?,
                matrices: [
                    m("self_attn.q_proj")?,
                    m("self_attn.k_proj")?,
                    m("self_attn.v_proj")?,
                    m("self_attn.o_proj")?,
                    m("mlp.gate_proj")?,
                    m("mlp.up_proj")?,
                    m("mlp.down_proj")?,
                ],
                cache,
            });
        }
        let norm = cubin::module(&device.ctx, "norm")?;
        let act = cubin::module(&device.ctx, "act")?;
        let rope = cubin::module(&device.ctx, "rope")?;
        let embed = cubin::module(&device.ctx, "embed")?;
        let kernels = Kernels {
            norm: cubin::bind(&norm, "norm", "rms_norm_bf16")?,
            residual: ops.residual,
            silu: cubin::bind(&act, "act", "silu_mul_split")?,
            embed: ops.embed,
            rotary: cubin::bind(&rope, "rope", "rotary_prefix_kv")?,
            code_embed: cubin::bind(&embed, "embed", "embed_code_broadcast")?,
            feedback: cubin::bind(&embed, "embed", "codebook_embedding_sum")?,
            policy: cubin::bind(&sample, "sample", "guided_topk_bf16")?,
            draw: cubin::bind(&sample, "sample", "categorical_sample_rows")?,
            rotary_device: cubin::bind(&rope, "rope", "rotary_prefix_kv_device")?,
            advance: ops.advance,
        };
        device.finish_upload()?;
        eprintln!(
            "MUSIC3_AR_SETUP chunk={chunk} capacity={capacity} paired_rows=2 weights={} depth_bytes={} sms={}",
            weights.bytes, ar.depth_manifest.resident_bytes, device.info.sms
        );
        Ok(Self {
            embeddings: ptr(weights.bf16("model.embed_tokens.weight")?, &device),
            norm_weight: ptr(weights.bf16("model.norm.weight")?, &device),
            head_weight: weights.matrix(&device.stream, "lm_head.weight")?,
            device,
            weights,
            layers,
            blas,
            kernels,
            work,
            flash,
            table,
            chunk,
            capacity,
            position: 0,
            depth,
            policy,
            frames,
            cursor,
            graphs: None,
            initial_free,
            admitted_bytes: free,
        })
    }

    fn capture(&mut self, mut program: impl FnMut(&mut Self) -> Result<()>) -> Result<CudaGraph> {
        let s = self.device.stream.clone();
        s.memcpy_htod(&[0i32], &mut self.cursor)?;
        program(self)?;
        s.synchronize()?;
        s.memcpy_htod(&[0i32], &mut self.cursor)?;
        s.synchronize()?;
        #[cfg(feature = "cuda")]
        let graph = {
            use cudarc::driver::sys;
            s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let result = program(self);
            let captured = crate::backend::gpu::ops::linear::skinny_fault::end_capture(
                s.clone(),
                sys::CUgraphInstantiate_flags(0),
            );
            result?;
            let graph = captured?.context("Music3 graph capture was empty")?;
            graph.upload()?;
            graph
        };
        #[cfg(feature = "rocm")]
        let graph = {
            let capture = s.begin_capture()?;
            let result = program(self);
            let captured = capture.finish();
            result?;
            captured?
        };
        s.synchronize()?;
        Ok(graph)
    }

    fn prepare_graphs(&mut self) -> Result<()> {
        if self.graphs.is_some() {
            return Ok(());
        }
        self.device
            .stream
            .memcpy_htod(&[151675, 0, 0, 0, 0, 0, 0, 0], &mut self.policy.codes)?;
        let saved = self.position;
        self.position = 0;
        let global = if self.weights.dense.is_none() {
            vec![self.capture(|ar| ar.decode_program())?]
        } else {
            let mut graphs = Vec::new();
            for index in 0..self.layers.len() {
                self.weights
                    .dense
                    .as_mut()
                    .context("streamed graph plan")?
                    .begin(index, &self.device.stream)?;
                graphs.push(self.capture(|ar| {
                    if index == 0 {
                        ar.embed_feedback()?;
                    }
                    ar.layer_compute(index, 1)
                })?);
                self.weights
                    .dense
                    .as_mut()
                    .context("streamed graph plan")?
                    .end(index, &self.device.stream)?;
            }
            graphs.push(self.capture(|ar| ar.decode_finish())?);
            graphs
        };
        let mut depth = Vec::new();
        for book in 1..8 {
            depth.push(self.capture(|ar| {
                ar.depth.position = if book == 1 { 0 } else { book };
                ar.depth_program(book)
            })?);
        }
        self.position = saved;
        self.device
            .stream
            .memcpy_htod(&[saved as i32], &mut self.cursor)?;
        eprintln!(
            "MUSIC3_AR_GRAPHS global={} depth={} streamed={} cursor_device=true",
            global.len(),
            depth.len(),
            self.weights.dense.is_some()
        );
        self.graphs = Some(Graphs { global, depth });
        let used = self
            .initial_free
            .saturating_sub(self.device.ctx.mem_get_info()?.0);
        ensure!(
            used <= self.admitted_bytes,
            "AR weights/state/graphs exceed admitted device bytes: used={used} admitted={}",
            self.admitted_bytes
        );
        eprintln!(
            "MUSIC3_AR_CAPACITY device_bytes={used} admitted_bytes={} capacity={} feature_host_bytes={} pinned_feature_tile_bytes=65536",
            self.admitted_bytes,
            self.capacity,
            self.frames * 131072
        );
        Ok(())
    }

    fn decode_finish(&mut self) -> Result<()> {
        self.finish_global(1)?;
        unsafe {
            self.device
                .stream
                .launch_builder(&self.kernels.advance)
                .arg(&ptr(&self.cursor, &self.device))
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    fn decode_program(&mut self) -> Result<()> {
        self.embed_feedback()?;
        for index in 0..self.layers.len() {
            self.layer(index, 1)?;
        }
        self.decode_finish()
    }

    fn decode(&mut self, graphs: bool) -> Result<()> {
        ensure!(self.position < self.capacity, "AR decode cache capacity");
        if graphs {
            let global = &self
                .graphs
                .as_ref()
                .context("AR graphs not prepared")?
                .global;
            if let Some(streaming) = &mut self.weights.dense {
                for (index, graph) in global[..self.layers.len()].iter().enumerate() {
                    streaming.begin(index, &self.device.stream)?;
                    graph.launch()?;
                    streaming.end(index, &self.device.stream)?;
                }
                global.last().context("AR graph finish")?.launch()?;
            } else {
                global[0].launch()?;
            }
        } else {
            self.decode_program()?;
        }
        self.position += 1;
        Ok(())
    }

    fn distribution(&self, semantic: bool) -> Result<()> {
        let d = &self.device;
        let (logits, vocab, begin, count, extra, conditional) = if semantic {
            (&self.work.logits, 200000, 151675, 16384, 151670, 50)
        } else {
            (&self.depth.logits, 1024, 0, 1024, -1, 0)
        };
        unsafe {
            d.stream
                .launch_builder(&self.kernels.policy)
                .arg(&ptr(logits, d))
                .arg(&ptr(&self.policy.probabilities, d))
                .arg(&ptr(&self.policy.scratch, d))
                .arg(&ptr(&self.policy.thresholds, d))
                .arg(&ptr(&self.policy.keep, d))
                .arg(&vocab)
                .arg(&begin)
                .arg(&count)
                .arg(&extra)
                .arg(&conditional)
                .arg(&50i32)
                .arg(&1.5f32)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    fn draw(
        &self,
        codebook: usize,
        seed: u64,
        draw: u64,
        margins: Option<&mut Vec<f32>>,
    ) -> Result<()> {
        ensure!(codebook < 8, "AR draw codebook");
        let vocab = if codebook == 0 { 200000i64 } else { 1024i64 };
        unsafe {
            self.device
                .stream
                .launch_builder(&self.kernels.draw)
                .arg(&ptr(&self.policy.probabilities, &self.device))
                .arg(&(ptr(&self.policy.codes, &self.device) + (codebook * 4) as u64))
                .arg(&1i32)
                .arg(&vocab)
                .arg(&seed)
                .arg(&draw)
                .arg(&ptr(&self.policy.counter_base, &self.device))
                .arg(&256i32)
                .arg(&ptr(&self.policy.history, &self.device))
                .arg(&0i32)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        if let Some(margins) = margins {
            let row = self
                .device
                .stream
                .clone_dtoh(&self.policy.probabilities.slice(..vocab as usize))?;
            let code = self
                .device
                .stream
                .clone_dtoh(&self.policy.codes.slice(codebook..codebook + 1))?[0]
                as usize;
            let chosen = row[code];
            let top = row.iter().copied().fold(0.0f32, f32::max);
            margins.push(top - chosen);
        }
        Ok(())
    }

    fn code_embedding(&self, codebook: usize) -> Result<()> {
        ensure!(codebook < 7, "AR projected codebook");
        let d = &self.device;
        let (table, offset, vocab) = if codebook == 0 {
            (self.embeddings, 0, 200000)
        } else {
            (self.depth.embeddings, ((codebook - 1) * 1024) as i32, 1024)
        };
        unsafe {
            d.stream
                .launch_builder(&self.kernels.code_embed)
                .arg(&table)
                .arg(&(ptr(&self.policy.codes, d) + (codebook * 4) as u64))
                .arg(&ptr(&self.work.hidden, d))
                .arg(&offset)
                .arg(&vocab)
                .arg(&4096i32)
                .arg(&2i32)
                .launch(LaunchConfig::for_num_elems(8192))?;
        }
        self.project_depth(&self.work.hidden, codebook + 1)
    }

    fn frame_depth(
        &mut self,
        seed: Option<(u64, u64)>,
        graphs: bool,
        mut observe: impl FnMut(&Self, usize) -> Result<()>,
        mut margins: Option<&mut Vec<f32>>,
    ) -> Result<()> {
        self.depth.position = 0;
        for codebook in 1..8 {
            if graphs {
                self.graphs
                    .as_ref()
                    .context("AR depth graphs not prepared")?
                    .depth[codebook - 1]
                    .launch()?;
                self.depth.position = codebook + 1;
            } else {
                self.depth_program(codebook)?;
            }
            observe(self, codebook)?;
            if let Some((seed, base)) = seed {
                self.draw(
                    codebook,
                    seed,
                    base + codebook as u64,
                    margins.as_deref_mut(),
                )?;
            }
        }
        Ok(())
    }

    fn depth_program(&mut self, codebook: usize) -> Result<()> {
        if codebook == 1 {
            self.project_depth(&self.work.last, 0)?;
            self.feature_part(&self.work.last, 0)?;
        }
        self.code_embedding(codebook - 1)?;
        self.depth_step(codebook, true)?;
        self.distribution(false)?;
        self.feature_part(&self.depth.last, codebook)
    }

    fn feature_part(&self, source: &CudaSlice<bf16>, part: usize) -> Result<()> {
        unsafe {
            dtod_raw(
                ptr(&self.policy.features, &self.device) + (part * 8192) as u64,
                ptr(source, &self.device),
                8192,
                &self.device.stream,
            )?;
        }
        Ok(())
    }

    fn embed_feedback(&self) -> Result<()> {
        let d = &self.device;
        unsafe {
            d.stream
                .launch_builder(&self.kernels.feedback)
                .arg(&self.embeddings)
                .arg(&self.depth.embeddings)
                .arg(&ptr(&self.policy.codes, d))
                .arg(&ptr(&self.work.hidden, d))
                .arg(&151675i32)
                .arg(&16384i32)
                .arg(&7i32)
                .arg(&1024i32)
                .arg(&4096i32)
                .arg(&2i32)
                .arg(&(8.0f32.sqrt().recip()))
                .launch(LaunchConfig::for_num_elems(8192))?;
        }
        Ok(())
    }

    pub fn generate(
        &mut self,
        prompt: &[u32],
        recorded: Option<&[u32]>,
        seed: u64,
    ) -> Result<Vec<f32>> {
        self.prepare_graphs()?;
        self.run(prompt, recorded, seed, true, |_, _, _| Ok(()), None)
    }

    /// Free-running native sampling: returns the features, the drawn code
    /// rows (semantic first, the END row's depth entries are zeros) and
    /// the per-draw sampling margin max_prob - p(chosen).
    pub(crate) fn generate_sampled(
        &mut self,
        prompt: &[u32],
        seed: u64,
    ) -> Result<(Vec<f32>, Vec<u32>, Vec<f32>)> {
        self.prepare_graphs()?;
        let mut codes = Vec::new();
        let mut margins = Vec::new();
        let features = self.run(
            prompt,
            None,
            seed,
            true,
            |_, _, _| Ok(()),
            Some((&mut codes, &mut margins)),
        )?;
        Ok((features, codes, margins))
    }

    fn run(
        &mut self,
        prompt: &[u32],
        recorded: Option<&[u32]>,
        seed: u64,
        graphs: bool,
        mut observe: impl FnMut(&Self, usize, usize) -> Result<()>,
        mut sink: Option<(&mut Vec<u32>, &mut Vec<f32>)>,
    ) -> Result<Vec<f32>> {
        if let Some(codes) = recorded {
            ensure!(
                (codes.len() == (self.frames + 1) * 8
                    || (codes.len() % 8 == 1
                        && codes.len() <= self.frames * 8 + 1
                        && codes.last() == Some(&151670)))
                    && codes
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .all(|row| (151675..168059).contains(&row[0])
                            && row[1..].iter().all(|&id| id < 1024)),
                "AR recorded draw extent/range"
            );
        }
        self.prefill(prompt)?;
        let mut features = Vec::with_capacity(self.frames * 32768);
        for frame in 0..=self.frames {
            self.head()?;
            self.distribution(true)?;
            observe(self, frame, 0)?;
            if let Some(codes) = recorded {
                let end = (frame * 8 + 8).min(codes.len());
                ensure!(frame * 8 < end, "AR recorded draw exhaustion");
                self.device.stream.memcpy_htod(
                    &codes[frame * 8..end],
                    &mut self.policy.codes.slice_mut(..end - frame * 8),
                )?;
            } else {
                let margins = sink.as_mut().map(|(_, margins)| &mut **margins);
                self.draw(0, seed, (frame * 8) as u64, margins)?;
            }
            let semantic = self
                .device
                .stream
                .clone_dtoh(&self.policy.codes.slice(..1))?[0];
            if semantic == 151670 {
                if let Some((codes, _)) = sink.as_mut() {
                    codes.extend_from_slice(&[semantic, 0, 0, 0, 0, 0, 0, 0]);
                }
                break;
            }
            ensure!(
                (151675..168059).contains(&semantic),
                "AR sampled semantic code range"
            );
            self.frame_depth(
                recorded.is_none().then_some((seed, (frame * 8) as u64)),
                graphs,
                |ar, book| observe(ar, frame, book),
                sink.as_mut().map(|(_, margins)| &mut **margins),
            )?;
            if let Some((codes, _)) = sink.as_mut() {
                let row = self
                    .device
                    .stream
                    .clone_dtoh(&self.policy.codes.slice(..8))?;
                codes.extend_from_slice(&row);
            }
            if frame > 0 {
                unsafe {
                    dtoh_async(
                        self.policy.host_features.as_mut_slice()?,
                        ptr(&self.policy.features, &self.device),
                        &self.device.stream,
                    )?;
                }
                self.device.stream.synchronize()?;
                features.extend(
                    self.policy
                        .host_features
                        .as_slice()?
                        .iter()
                        .copied()
                        .map(f32::from),
                );
                if frame == self.frames {
                    break;
                }
            }
            self.decode(graphs)?;
        }
        ensure!(!features.is_empty(), "AR generated zero audio frames");
        Ok(features)
    }

    fn linear(
        &self,
        weight: Tensor<bf16, 2>,
        input: &CudaSlice<bf16>,
        output: &CudaSlice<bf16>,
        rows: usize,
    ) -> Result<()> {
        self.blas.linear_typed(
            ExecutionPhase::Prefill,
            LinearWeightRef::Bf16(weight),
            matrix(input, &self.device, rows, weight.shape[1] as usize)?,
            &mut TensorMut(matrix(
                output,
                &self.device,
                rows,
                weight.shape[0] as usize,
            )?),
        )
    }

    fn norm(
        &self,
        input: &CudaSlice<bf16>,
        weight: u64,
        output: &CudaSlice<bf16>,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        unsafe {
            self.device
                .stream
                .launch_builder(&self.kernels.norm)
                .arg(&ptr(input, &self.device))
                .arg(&weight)
                .arg(&ptr(output, &self.device))
                .arg(&(rows as i32))
                .arg(&(width as i32))
                .arg(&1e-6f32)
                .launch(LaunchConfig {
                    grid_dim: (rows as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    fn add(&self, input: &CudaSlice<bf16>, other: &CudaSlice<bf16>, count: usize) -> Result<()> {
        unsafe {
            self.device
                .stream
                .launch_builder(&self.kernels.residual)
                .arg(&ptr(input, &self.device))
                .arg(&ptr(other, &self.device))
                .arg(&(count as i32))
                .launch(LaunchConfig::for_num_elems(count as u32))?;
        }
        Ok(())
    }

    fn layer(&mut self, index: usize, rows: usize) -> Result<()> {
        if let Some(streaming) = &mut self.weights.dense {
            streaming.begin(index, &self.device.stream)?;
        }
        self.layer_compute(index, rows)?;
        if let Some(streaming) = &mut self.weights.dense {
            streaming.end(index, &self.device.stream)?;
        }
        Ok(())
    }

    fn layer_compute(&mut self, index: usize, rows: usize) -> Result<()> {
        let layer = &self.layers[index];
        let n = rows * 2;
        self.norm(
            &self.work.hidden,
            layer.norm[0],
            &self.work.normalized,
            n,
            4096,
        )?;
        for (weight, out) in
            layer.matrices[..3]
                .iter()
                .zip([&self.work.q, &self.work.k, &self.work.v])
        {
            self.linear(*weight, &self.work.normalized, out, n)?;
        }
        self.norm(&self.work.q, layer.q_norm, &self.work.q_norm, n * 32, 128)?;
        self.norm(&self.work.k, layer.k_norm, &self.work.k_norm, n * 8, 128)?;
        for branch in 0..2 {
            let (k, v) = &layer.cache[branch];
            let d = &self.device;
            let q = ptr(&self.work.q_norm, d) + (branch * rows * 4096 * 2) as u64;
            let key = ptr(&self.work.k_norm, d) + (branch * rows * 1024 * 2) as u64;
            let value = ptr(&self.work.v, d) + (branch * rows * 1024 * 2) as u64;
            unsafe {
                d.stream
                    .launch_builder(&self.kernels.rotary_device)
                    .arg(&q)
                    .arg(&key)
                    .arg(&value)
                    .arg(&ptr(k, d))
                    .arg(&ptr(v, d))
                    .arg(&ptr(&self.table, d))
                    .arg(&ptr(&self.cursor, d))
                    .arg(&(rows as i32))
                    .arg(&32i32)
                    .arg(&8i32)
                    .arg(&128i32)
                    .arg(&128i32)
                    .arg(&(self.capacity as i32))
                    .launch(LaunchConfig::for_num_elems((rows * 40 * 128) as u32))?;
                dtod_raw(ptr(&self.work.branch_q, d), q, rows * 4096 * 2, &d.stream)?;
            }
            self.flash.run(
                &self.work.branch_q,
                4096,
                k,
                v,
                &mut self.work.branch_out,
                Shape {
                    rows,
                    start: self.position,
                    capacity: self.capacity,
                    q_heads: 32,
                    kv_heads: 8,
                    head_dim: 128,
                    causal: true,
                    window_left: None,
                },
            )?;
            unsafe {
                dtod_raw(
                    ptr(&self.work.attention, d) + (branch * rows * 4096 * 2) as u64,
                    ptr(&self.work.branch_out, d),
                    rows * 4096 * 2,
                    &d.stream,
                )?;
            }
        }
        self.finish_layer(layer, n)
    }

    fn finish_layer(&self, layer: &Layer, n: usize) -> Result<()> {
        let width = layer.matrices[4].shape[0] as usize;
        self.linear(
            layer.matrices[3],
            &self.work.attention,
            &self.work.projected,
            n,
        )?;
        self.add(&self.work.hidden, &self.work.projected, n * 4096)?;
        self.norm(
            &self.work.hidden,
            layer.norm[1],
            &self.work.normalized,
            n,
            4096,
        )?;
        self.linear(layer.matrices[4], &self.work.normalized, &self.work.gate, n)?;
        self.linear(layer.matrices[5], &self.work.normalized, &self.work.up, n)?;
        unsafe {
            self.device
                .stream
                .launch_builder(&self.kernels.silu)
                .arg(&ptr(&self.work.gate, &self.device))
                .arg(&ptr(&self.work.up, &self.device))
                .arg(&ptr(&self.work.activated, &self.device))
                .arg(&((n * width) as i32))
                .arg(&0i32)
                .launch(LaunchConfig::for_num_elems((n * width) as u32))?;
        }
        self.linear(
            layer.matrices[6],
            &self.work.activated,
            &self.work.projected,
            n,
        )?;
        self.add(&self.work.hidden, &self.work.projected, n * 4096)?;
        Ok(())
    }

    fn depth_layer(&mut self, index: usize, rows: usize, start: usize) -> Result<()> {
        let layer = &self.depth.layers[index];
        let n = 2 * rows;
        self.norm(
            &self.work.hidden,
            layer.norm[0],
            &self.work.normalized,
            n,
            4096,
        )?;
        for (weight, out) in
            layer.matrices[..3]
                .iter()
                .zip([&self.work.q, &self.work.k, &self.work.v])
        {
            self.linear(*weight, &self.work.normalized, out, n)?;
        }
        for branch in 0..2 {
            let (k, v) = &layer.cache[branch];
            let d = &self.device;
            let offset = (branch * rows * 4096 * 2) as u64;
            let q = ptr(&self.work.q, d) + offset;
            let key = ptr(&self.work.k, d) + offset;
            let value = ptr(&self.work.v, d) + offset;
            unsafe {
                d.stream
                    .launch_builder(&self.kernels.rotary)
                    .arg(&q)
                    .arg(&key)
                    .arg(&value)
                    .arg(&ptr(k, d))
                    .arg(&ptr(v, d))
                    .arg(&0u64)
                    .arg(&(start as i32))
                    .arg(&(rows as i32))
                    .arg(&16i32)
                    .arg(&16i32)
                    .arg(&256i32)
                    .arg(&0i32)
                    .arg(&16i32)
                    .launch(LaunchConfig::for_num_elems((rows * 32 * 256) as u32))?;
                dtod_raw(ptr(&self.work.branch_q, d), q, rows * 4096 * 2, &d.stream)?;
            }
            self.depth.flash.run(
                &self.work.branch_q,
                4096,
                k,
                v,
                &mut self.work.branch_out,
                Shape {
                    rows,
                    start,
                    capacity: 16,
                    q_heads: 16,
                    kv_heads: 16,
                    head_dim: 256,
                    causal: true,
                    window_left: None,
                },
            )?;
            unsafe {
                dtod_raw(
                    ptr(&self.work.attention, d) + offset,
                    ptr(&self.work.branch_out, d),
                    rows * 4096 * 2,
                    &d.stream,
                )?;
            }
        }
        self.finish_layer(layer, n)
    }

    fn project_depth(&self, input: &CudaSlice<bf16>, position: usize) -> Result<()> {
        ensure!(position < 8, "depth projection position");
        self.linear(self.depth.projection, input, &self.work.projected, 2)?;
        for branch in 0..2 {
            unsafe {
                dtod_raw(
                    ptr(&self.depth.sequence, &self.device)
                        + ((branch * 8 + position) * 4096 * 2) as u64,
                    ptr(&self.work.projected, &self.device) + (branch * 4096 * 2) as u64,
                    4096 * 2,
                    &self.device.stream,
                )?;
            }
        }
        Ok(())
    }

    #[cfg(test)]
    fn depth_embed(&mut self, code: u32, table: u64) -> Result<()> {
        self.device
            .stream
            .memcpy_htod(&[code, code], &mut self.work.ids.slice_mut(..2))?;
        unsafe {
            self.device
                .stream
                .launch_builder(&self.kernels.embed)
                .arg(&table)
                .arg(&ptr(&self.work.ids, &self.device))
                .arg(&ptr(&self.work.hidden, &self.device))
                .arg(&2i32)
                .arg(&4096i32)
                .launch(LaunchConfig::for_num_elems(8192))?;
        }
        Ok(())
    }

    #[cfg(test)]
    fn depth_begin(&mut self, semantic: u32) -> Result<()> {
        ensure!(semantic < 16384, "depth semantic code out of range");
        self.depth.position = 0;
        self.project_depth(&self.work.last, 0)?;
        self.depth_embed(semantic + 151675, self.embeddings)?;
        self.project_depth(&self.work.hidden, 1)
    }

    #[cfg(test)]
    fn depth_append(&mut self, codebook: usize, code: u32) -> Result<()> {
        ensure!(
            (1..7).contains(&codebook) && code < 1024,
            "depth codebook/offset range"
        );
        self.depth_embed(code + ((codebook - 1) * 1024) as u32, self.depth.embeddings)?;
        self.project_depth(&self.work.hidden, codebook + 1)
    }

    fn depth_step(&mut self, codebook: usize, cached: bool) -> Result<()> {
        ensure!(
            (1..=7).contains(&codebook)
                && self.depth.position == if codebook == 1 { 0 } else { codebook },
            "depth cache order/reset"
        );
        let start = if cached { self.depth.position } else { 0 };
        let end = codebook + 1;
        let rows = end - start;
        for branch in 0..2 {
            let destination =
                ptr(&self.work.hidden, &self.device) + (branch * rows * 4096 * 2) as u64;
            unsafe {
                dtod_raw(
                    destination,
                    ptr(&self.depth.sequence, &self.device)
                        + ((branch * 8 + start) * 4096 * 2) as u64,
                    rows * 4096 * 2,
                    &self.device.stream,
                )?;
                self.device
                    .stream
                    .launch_builder(&self.kernels.residual)
                    .arg(&destination)
                    .arg(&(self.depth.positions + (start * 4096 * 2) as u64))
                    .arg(&((rows * 4096) as i32))
                    .launch(LaunchConfig::for_num_elems((rows * 4096) as u32))?;
            }
        }
        for layer in 0..4 {
            self.depth_layer(layer, rows, start)?;
        }
        self.norm(
            &self.work.hidden,
            self.depth.norm,
            &self.work.normalized,
            2 * rows,
            4096,
        )?;
        for branch in 0..2 {
            unsafe {
                dtod_raw(
                    ptr(&self.depth.outputs, &self.device)
                        + ((branch * 8 + start) * 4096 * 2) as u64,
                    ptr(&self.work.normalized, &self.device) + (branch * rows * 4096 * 2) as u64,
                    rows * 4096 * 2,
                    &self.device.stream,
                )?;
                dtod_raw(
                    ptr(&self.depth.last, &self.device) + (branch * 4096 * 2) as u64,
                    ptr(&self.work.normalized, &self.device)
                        + ((branch * rows + rows - 1) * 4096 * 2) as u64,
                    4096 * 2,
                    &self.device.stream,
                )?;
            }
        }
        self.linear(
            self.depth.heads[codebook - 1],
            &self.depth.last,
            &self.depth.logits,
            2,
        )?;
        self.depth.position = end;
        Ok(())
    }

    fn forward(&mut self, rows: usize) -> Result<()> {
        ensure!(
            rows > 0 && rows <= self.chunk && self.position + rows <= self.capacity,
            "AR global cache capacity"
        );
        self.device
            .stream
            .memcpy_htod(&[self.position as i32], &mut self.cursor)?;
        for index in 0..self.layers.len() {
            self.layer(index, rows)?;
        }
        self.finish_global(rows)?;
        self.position += rows;
        self.device
            .stream
            .memcpy_htod(&[self.position as i32], &mut self.cursor)?;
        Ok(())
    }

    fn finish_global(&self, rows: usize) -> Result<()> {
        self.norm(
            &self.work.hidden,
            self.norm_weight,
            &self.work.normalized,
            rows * 2,
            4096,
        )?;
        for branch in 0..2 {
            unsafe {
                dtod_raw(
                    ptr(&self.work.last, &self.device) + (branch * 4096 * 2) as u64,
                    ptr(&self.work.normalized, &self.device)
                        + ((branch * rows + rows - 1) * 4096 * 2) as u64,
                    4096 * 2,
                    &self.device.stream,
                )?;
            }
        }
        Ok(())
    }

    fn prefill(&mut self, ids: &[u32]) -> Result<()> {
        ensure!(
            self.position == 0 && ids.len().is_multiple_of(2),
            "AR paired prompt/reset contract"
        );
        let prompt = ids.len() / 2;
        ensure!(
            prompt > 0
                && prompt <= 5000
                && prompt < self.capacity
                && ids.iter().all(|&id| id < 200000),
            "AR prompt extent/token"
        );
        for start in (0..prompt).step_by(self.chunk) {
            let rows = self.chunk.min(prompt - start);
            let mut pair = Vec::with_capacity(2 * rows);
            for branch in 0..2 {
                pair.extend_from_slice(
                    &ids[branch * prompt + start..branch * prompt + start + rows],
                );
            }
            self.device
                .stream
                .memcpy_htod(&pair, &mut self.work.ids.slice_mut(..pair.len()))?;
            unsafe {
                self.device
                    .stream
                    .launch_builder(&self.kernels.embed)
                    .arg(&self.embeddings)
                    .arg(&ptr(&self.work.ids, &self.device))
                    .arg(&ptr(&self.work.hidden, &self.device))
                    .arg(&((rows * 2) as i32))
                    .arg(&4096i32)
                    .launch(LaunchConfig::for_num_elems((rows * 2 * 4096) as u32))?;
            }
            self.forward(rows)?;
        }
        Ok(())
    }

    #[cfg(test)]
    fn feedback(&mut self, values: &[bf16]) -> Result<()> {
        ensure!(values.len() == 8192, "AR paired feedback shape");
        self.device
            .stream
            .memcpy_htod(values, &mut self.work.hidden.slice_mut(..8192))?;
        self.forward(1)
    }

    fn head(&self) -> Result<()> {
        self.linear(self.head_weight, &self.work.last, &self.work.logits, 2)
    }

    #[cfg(test)]
    fn logits(&self) -> Result<Vec<f32>> {
        self.head()?;
        Ok(self
            .device
            .stream
            .clone_dtoh(&self.work.logits)?
            .into_iter()
            .map(f32::from)
            .collect())
    }

    #[cfg(test)]
    fn hidden(&self) -> Result<Vec<f32>> {
        Ok(self
            .device
            .stream
            .clone_dtoh(&self.work.last)?
            .into_iter()
            .map(f32::from)
            .collect())
    }

    #[cfg(test)]
    fn kv_tail(&self, layer: usize, keys: bool) -> Result<Vec<f32>> {
        ensure!(
            layer < self.layers.len() && self.position > 0,
            "AR KV snapshot index"
        );
        let mut values = Vec::with_capacity(2048);
        for (k, v) in &self.layers[layer].cache {
            let buffer = if keys { k } else { v };
            for head in 0..8 {
                let offset = (head * self.capacity + self.position - 1) * 128;
                values.extend(
                    self.device
                        .stream
                        .clone_dtoh(&buffer.slice(offset..offset + 128))?
                        .into_iter()
                        .map(f32::from),
                );
            }
        }
        Ok(values)
    }
}

/// One production synthesis: the AR stage runs the prompt, its condition
/// features hand off to the synthesis stage, the AR runtime is released
/// before the synthesis weights load, and the flow + vocoder emit stereo
/// PCM.
pub fn generate(
    model: &Path,
    request: &crate::models::music3::Music3Request,
    runtime: &Path,
) -> Result<crate::models::music3::Music3Output> {
    Ok(generate_inner(model, request, runtime, None, None, None)?.3)
}

/// The chain results: the free-run codes, the drawn (or teacher-forced)
/// latent, the AR features and the output.
pub(crate) type Chain = (
    Vec<u32>,
    Vec<f32>,
    Vec<f32>,
    crate::models::music3::Music3Output,
);

/// The chain with optional teacher-forced draws; the public entry passes
/// none, the gates pass the recorded codes.
pub(crate) fn generate_inner(
    model: &Path,
    request: &crate::models::music3::Music3Request,
    runtime: &Path,
    recorded: Option<&[u32]>,
    initial: Option<&[f32]>,
    margins_out: Option<&mut Vec<f32>>,
) -> Result<Chain> {
    use crate::backend::gpu::models::music3::syn::Music3Syn;

    let spec = crate::models::music3::SynSpec::read(model)?;
    let length = spec.latent_length(request.frames)?;
    let channels = spec.in_channels as usize;
    ensure!(!request.prompt_ids.is_empty(), "empty AR prompt");
    ensure!(
        request.prompt_ids.len().is_multiple_of(2),
        "AR prompt ids are the paired cond/uncond layout [2, prompt_rows]; got {} elements",
        request.prompt_ids.len()
    );
    let handoff_width = spec.cond_layers as usize * spec.cond_hidden as usize;
    let total: usize = spec.upsampling.iter().map(|r| *r as usize).product();

    let device_ctx = Device::new(request.device)?;
    let (free, _t) = device_ctx.ctx.mem_get_info()?;
    let mut ar = Runtime::load(
        model,
        runtime,
        request.prompt_ids.len() / 2,
        request.frames,
        free,
        request.device,
    )?;
    let (features, codes) = match (recorded, margins_out) {
        (None, Some(margins)) => {
            let (features, codes, drawn_margins) =
                ar.generate_sampled(&request.prompt_ids, request.seed)?;
            *margins = drawn_margins;
            (features, codes)
        }
        _ => {
            let features = ar.generate(&request.prompt_ids, recorded, request.seed)?;
            (features, Vec::new())
        }
    };
    ensure!(
        features.len() == request.frames * handoff_width,
        "AR feature handoff: got {} elements, frames * cond_layers * cond_hidden = {}",
        features.len(),
        request.frames * handoff_width
    );
    drop(ar);

    // Workspace first: its bytes are measured from the real allocations.
    let mut ws =
        crate::backend::gpu::models::music3::syn::Music3Syn::workspace(&spec, &device_ctx, length)?;
    let (post_release, _t) = device_ctx.ctx.mem_get_info()?;
    let syn_bytes = syn_resident_bytes(model)?;
    let reserve = 1usize << 30;
    ensure!(
        synthesis_fits(post_release, syn_bytes),
        "synthesis BF16 weights, folds and conversion peak {} + {} reserve exceed free {} after AR release and workspace",
        syn_bytes,
        reserve,
        post_release
    );
    let mut engine = Music3Syn::load(model, &device_ctx, length)?;
    let s = &device_ctx.stream;
    let d_features = s.clone_htod(
        &features
            .iter()
            .map(|v| bf16::from_f32(*v))
            .collect::<Vec<_>>(),
    )?;
    let vision = cubin::module(&device_ctx.ctx, "vision_ops")?;
    let d_initial: CudaSlice<bf16> = match initial {
        Some(initial) => s.clone_htod(
            &initial
                .iter()
                .map(|v| bf16::from_f32(*v))
                .collect::<Vec<_>>(),
        )?,
        None => {
            let count = channels * length;
            let drawn = unsafe { s.alloc::<f32>(count)? };
            let sample = cubin::module(&device_ctx.ctx, "sample")?;
            let philox = cubin::bind(&sample, "sample", "philox_normal_f32")?;
            unsafe {
                s.launch_builder(&philox)
                    .arg(&request.seed)
                    .arg(&MUSIC3_NORMAL_STREAM)
                    .arg(&drawn)
                    .arg(&(count as i64))
                    .launch(crate::backend::gpu::ops::common::grid(
                        (count.div_ceil(4)).div_ceil(256).max(1),
                        256,
                    ))?;
            }
            let cast = cubin::bind(&vision, "vision_ops", "vision_affine_cast_bf16")?;
            let mut converted = s.alloc_zeros::<bf16>(count)?;
            unsafe {
                s.launch_builder(&cast)
                    .arg(&drawn)
                    .arg(&mut converted)
                    .arg(&(count as u64))
                    .arg(&0.0f32)
                    .arg(&1.0f32)
                    .launch(crate::backend::gpu::ops::common::flat(count))?;
            }
            converted
        }
    };
    let mut audio = unsafe { s.alloc::<bf16>(2 * length * total)? };
    engine.synthesize(&mut ws, &d_features, request.frames, &d_initial, &mut audio)?;
    let upcast = cubin::bind(&vision, "vision_ops", "vision_upcast_f32")?;
    let mut pcm = s.alloc_zeros::<f32>(audio.len())?;
    let mut latent = s.alloc_zeros::<f32>(d_initial.len())?;
    unsafe {
        s.launch_builder(&upcast)
            .arg(&audio)
            .arg(&mut pcm)
            .arg(&(audio.len() as u32))
            .launch(crate::backend::gpu::ops::common::flat(audio.len()))?;
        s.launch_builder(&upcast)
            .arg(&d_initial)
            .arg(&mut latent)
            .arg(&(d_initial.len() as u32))
            .launch(crate::backend::gpu::ops::common::flat(d_initial.len()))?;
    }
    let pcm = s.clone_dtoh(&pcm)?;
    let drawn_latent = s.clone_dtoh(&latent)?;
    Ok((
        codes,
        drawn_latent,
        features,
        crate::models::music3::Music3Output { pcm },
    ))
}

/// Normal-draw stream offset: counter[1] = 1, disjoint from the AR
/// categorical draw whose counter is (draw, 0, 0, 0).
pub(crate) const MUSIC3_NORMAL_STREAM: u64 = 1 << 32;

/// BF16 resident weights, vocoder folds, and the largest F32 tensor
/// temporarily resident during in-memory conversion.
fn syn_resident_bytes(model: &Path) -> Result<usize> {
    let spec = crate::models::music3::SynSpec::read(model)?;
    let mut tensors = Vec::new();
    for component in ["transformer", "condition_encoder", "vocoder"] {
        let mapped = crate::format::checkpoint::MappedCheckpoint::open_component(
            &model.join(component),
            "diffusion_pytorch_model",
        )?;
        let manifest = match component {
            "transformer" => spec.manifest_transformer(&mapped)?,
            "condition_encoder" => spec.manifest_condition(&mapped)?,
            "vocoder" => spec.manifest_vocoder(&mapped)?,
            _ => unreachable!(),
        };
        for (name, entry) in &manifest.entries {
            if entry.load {
                ensure!(
                    entry.dtype == safetensors::Dtype::F32,
                    "synthesis source {name} is not F32"
                );
                tensors.push((component, name.clone(), entry.bytes));
            }
        }
    }
    synthesis_bytes(&tensors)
}

fn synthesis_bytes(tensors: &[(&str, String, usize)]) -> Result<usize> {
    let mut resident = 0usize;
    let mut folds = 0usize;
    let mut conversion_peak = 0usize;
    for (component, name, bytes) in tensors {
        ensure!(bytes % 2 == 0, "odd synthesis tensor byte count {name}");
        resident = resident
            .checked_add(bytes / 2)
            .context("synthesis BF16 byte count overflow")?;
        if *component == "vocoder" && name.ends_with(".weight_v") {
            folds = folds
                .checked_add(bytes / 2)
                .context("vocoder fold byte count overflow")?;
        }
        conversion_peak = conversion_peak.max(*bytes);
    }
    resident
        .checked_add(folds)
        .and_then(|bytes| bytes.checked_add(conversion_peak))
        .context("synthesis loading peak overflow")
}

fn synthesis_fits(free: usize, syn_bytes: usize) -> bool {
    syn_bytes
        .checked_add(1 << 30)
        .is_some_and(|required| free > required)
}

/// Published F32 synthesis weights stored as BF16 device bytes.
pub struct Music3SynWeights {
    pub flow: Music3FlowWeights,
    pub cond: Music3CondWeights,
    pub vocoder: Music3VocoderWeights,
}

pub struct Music3FlowWeights {
    pub blocks: Vec<Music3FlowBlock>,
    /// k=1 conv over the concat channels, stored [out, in].
    pub preprocess: CudaSlice<u8>,
    pub postprocess: CudaSlice<u8>,
    pub proj_in: CudaSlice<u8>,
    pub proj_out: CudaSlice<u8>,
    /// Fourier projection weight [fourier_dim / 2, 1].
    pub time_proj: CudaSlice<u8>,
    pub time_l1_w: CudaSlice<u8>,
    pub time_l1_b: CudaSlice<u8>,
    pub time_l2_w: CudaSlice<u8>,
    pub time_l2_b: CudaSlice<u8>,
}

pub struct Music3FlowBlock {
    pub to_q: CudaSlice<u8>,
    pub to_k: CudaSlice<u8>,
    pub to_v: CudaSlice<u8>,
    pub to_out: CudaSlice<u8>,
    pub norm1_w: CudaSlice<u8>,
    pub norm1_b: CudaSlice<u8>,
    pub norm2_w: CudaSlice<u8>,
    pub norm2_b: CudaSlice<u8>,
    pub ff_in_w: CudaSlice<u8>,
    pub ff_in_b: CudaSlice<u8>,
    pub ff_out_w: CudaSlice<u8>,
    pub ff_out_b: CudaSlice<u8>,
}

pub struct Music3CondWeights {
    /// Conv1d k=3 over the fused condition layers, stored [out, in, 3].
    pub proj_w: CudaSlice<u8>,
    pub proj_b: CudaSlice<u8>,
    pub layer_weight_logits: CudaSlice<u8>,
    pub layer_scale: CudaSlice<u8>,
}

pub struct Music3VocoderWeights {
    pub dec_in_proj_w: CudaSlice<u8>,
    pub dec_in_proj_b: CudaSlice<u8>,
    pub conv_in_g: CudaSlice<u8>,
    pub conv_in_v: CudaSlice<u8>,
    pub conv_in_b: CudaSlice<u8>,
    pub blocks: Vec<Music3VocoderBlock>,
    pub snake_out_alpha: CudaSlice<u8>,
    pub conv_out_g: CudaSlice<u8>,
    pub conv_out_v: CudaSlice<u8>,
    pub conv_out_b: CudaSlice<u8>,
}

pub struct Music3VocoderBlock {
    pub snake1_alpha: CudaSlice<u8>,
    /// Weight-norm transposed conv: g [out, 1, 1], v [in, out, kernel].
    pub conv_t_g: CudaSlice<u8>,
    pub conv_t_v: CudaSlice<u8>,
    pub conv_t_b: CudaSlice<u8>,
    /// Dilations 1, 3, 9 in unit order.
    pub units: Vec<Music3VocoderResUnit>,
}

pub struct Music3VocoderResUnit {
    pub snake1_alpha: CudaSlice<u8>,
    pub snake2_alpha: CudaSlice<u8>,
    pub c1_g: CudaSlice<u8>,
    pub c1_v: CudaSlice<u8>,
    pub c1_b: CudaSlice<u8>,
    pub c2_g: CudaSlice<u8>,
    pub c2_v: CudaSlice<u8>,
    pub c2_b: CudaSlice<u8>,
}

impl Music3SynWeights {
    pub(crate) fn load(
        dir: &Path,
        spec: &crate::models::music3::SynSpec,
        d: &Device,
    ) -> Result<Self> {
        let dim = spec.flow_dim() as usize;
        let concat = spec.concat_channels() as usize;
        let ff = spec.flow_ff_inner as usize;
        let mapped_transformer = crate::format::checkpoint::MappedCheckpoint::open_component(
            &dir.join("transformer"),
            "diffusion_pytorch_model",
        )?;
        let manifest_transformer = spec.manifest_transformer(&mapped_transformer)?;
        let (flow, _) = checkpoint_mapped(
            &mapped_transformer,
            d,
            Some(&manifest_transformer),
            false,
            |l| {
                let bf16 = |l: &mut Loader<'_>, name: &str, shape: &[usize]| {
                    l.load_bytes_bf16_from_f32(name, shape)
                };
                let mut blocks = Vec::with_capacity(spec.flow_layers as usize);
                for i in 0..spec.flow_layers as usize {
                    let p = format!("transformer_blocks.{i}");
                    blocks.push(Music3FlowBlock {
                        to_q: bf16(l, &format!("{p}.attn.to_q.weight"), &[dim, dim])?,
                        to_k: bf16(l, &format!("{p}.attn.to_k.weight"), &[dim, dim])?,
                        to_v: bf16(l, &format!("{p}.attn.to_v.weight"), &[dim, dim])?,
                        to_out: bf16(l, &format!("{p}.attn.to_out.0.weight"), &[dim, dim])?,
                        norm1_w: bf16(l, &format!("{p}.norm1.weight"), &[dim])?,
                        norm1_b: bf16(l, &format!("{p}.norm1.bias"), &[dim])?,
                        norm2_w: bf16(l, &format!("{p}.norm2.weight"), &[dim])?,
                        norm2_b: bf16(l, &format!("{p}.norm2.bias"), &[dim])?,
                        ff_in_w: bf16(l, &format!("{p}.ff_in.weight"), &[2 * ff, dim])?,
                        ff_in_b: bf16(l, &format!("{p}.ff_in.bias"), &[2 * ff])?,
                        ff_out_w: bf16(l, &format!("{p}.ff_out.weight"), &[dim, ff])?,
                        ff_out_b: bf16(l, &format!("{p}.ff_out.bias"), &[dim])?,
                    });
                }
                Ok(Music3FlowWeights {
                    blocks,
                    preprocess: bf16(l, "preprocess_conv.weight", &[concat, concat, 1])?,
                    postprocess: bf16(
                        l,
                        "postprocess_conv.weight",
                        &[spec.in_channels as usize, spec.in_channels as usize, 1],
                    )?,
                    proj_in: bf16(l, "proj_in.weight", &[dim, concat])?,
                    proj_out: bf16(l, "proj_out.weight", &[spec.in_channels as usize, dim])?,
                    time_proj: bf16(l, "time_proj.weight", &[spec.fourier_dim as usize / 2, 1])?,
                    time_l1_w: bf16(
                        l,
                        "time_embed.linear_1.weight",
                        &[dim, spec.fourier_dim as usize],
                    )?,
                    time_l1_b: bf16(l, "time_embed.linear_1.bias", &[dim])?,
                    time_l2_w: bf16(l, "time_embed.linear_2.weight", &[dim, dim])?,
                    time_l2_b: bf16(l, "time_embed.linear_2.bias", &[dim])?,
                })
            },
        )?;

        let cond_hidden = spec.cond_hidden as usize;
        let layers = spec.cond_layers as usize;
        let mapped_condition_encoder = crate::format::checkpoint::MappedCheckpoint::open_component(
            &dir.join("condition_encoder"),
            "diffusion_pytorch_model",
        )?;
        let manifest_condition_encoder = spec.manifest_condition(&mapped_condition_encoder)?;
        let (cond, _) = checkpoint_mapped(
            &mapped_condition_encoder,
            d,
            Some(&manifest_condition_encoder),
            false,
            |l| {
                let bf16 = |l: &mut Loader<'_>, name: &str, shape: &[usize]| {
                    l.load_bytes_bf16_from_f32(name, shape)
                };
                Ok(Music3CondWeights {
                    proj_w: bf16(l, "proj.weight", &[spec.cond_out as usize, cond_hidden, 3])?,
                    proj_b: bf16(l, "proj.bias", &[spec.cond_out as usize])?,
                    layer_weight_logits: bf16(l, "layer_weight_logits", &[layers])?,
                    layer_scale: bf16(l, "layer_scale", &[1])?,
                })
            },
        )?;

        // DAC-style decoder: each stage halves the channels while upsampling
        // by its ratio; conv_t kernel = 2 * stride, res units at stage output.
        let hidden = spec.decoder_hidden as usize;
        let mut block_dims = Vec::with_capacity(spec.upsampling.len());
        let mut stage_input = hidden;
        for ratio in &spec.upsampling {
            let output = stage_input / 2;
            block_dims.push((stage_input, output, *ratio as usize));
            stage_input = output;
        }
        let tail = stage_input;
        let mapped_vocoder = crate::format::checkpoint::MappedCheckpoint::open_component(
            &dir.join("vocoder"),
            "diffusion_pytorch_model",
        )?;
        let manifest_vocoder = spec.manifest_vocoder(&mapped_vocoder)?;
        let (vocoder, _) =
            checkpoint_mapped(&mapped_vocoder, d, Some(&manifest_vocoder), false, |l| {
                let bf16 = |l: &mut Loader<'_>, name: &str, shape: &[usize]| {
                    l.load_bytes_bf16_from_f32(name, shape)
                };
                let mut blocks = Vec::with_capacity(block_dims.len());
                for (i, &(in_dim, out_dim, stride)) in block_dims.iter().enumerate() {
                    let kernel = 2 * stride;
                    let b = format!("blocks.{i}");
                    let mut units = Vec::with_capacity(3);
                    for u in 1..=3 {
                        let ru = format!("{b}.res_unit{u}");
                        units.push(Music3VocoderResUnit {
                            snake1_alpha: bf16(l, &format!("{ru}.snake1.alpha"), &[1, out_dim, 1])?,
                            snake2_alpha: bf16(l, &format!("{ru}.snake2.alpha"), &[1, out_dim, 1])?,
                            c1_g: bf16(l, &format!("{ru}.conv1.weight_g"), &[out_dim, 1, 1])?,
                            c1_v: bf16(l, &format!("{ru}.conv1.weight_v"), &[out_dim, out_dim, 7])?,
                            c1_b: bf16(l, &format!("{ru}.conv1.bias"), &[out_dim])?,
                            c2_g: bf16(l, &format!("{ru}.conv2.weight_g"), &[out_dim, 1, 1])?,
                            c2_v: bf16(l, &format!("{ru}.conv2.weight_v"), &[out_dim, out_dim, 1])?,
                            c2_b: bf16(l, &format!("{ru}.conv2.bias"), &[out_dim])?,
                        });
                    }
                    blocks.push(Music3VocoderBlock {
                        snake1_alpha: bf16(l, &format!("{b}.snake1.alpha"), &[1, in_dim, 1])?,
                        conv_t_g: bf16(l, &format!("{b}.conv_t1.weight_g"), &[in_dim, 1, 1])?,
                        conv_t_v: bf16(
                            l,
                            &format!("{b}.conv_t1.weight_v"),
                            &[in_dim, out_dim, kernel],
                        )?,
                        conv_t_b: bf16(l, &format!("{b}.conv_t1.bias"), &[out_dim])?,
                        units,
                    });
                }
                Ok(Music3VocoderWeights {
                    dec_in_proj_w: bf16(
                        l,
                        "dec_in_proj.weight",
                        &[
                            spec.decoder_input as usize,
                            spec.vocoder_stream_channels() as usize,
                            1,
                        ],
                    )?,
                    dec_in_proj_b: bf16(l, "dec_in_proj.bias", &[spec.decoder_input as usize])?,
                    conv_in_g: bf16(l, "conv_in.weight_g", &[hidden, 1, 1])?,
                    conv_in_v: bf16(
                        l,
                        "conv_in.weight_v",
                        &[hidden, spec.decoder_input as usize, 7],
                    )?,
                    conv_in_b: bf16(l, "conv_in.bias", &[hidden])?,
                    blocks,
                    snake_out_alpha: bf16(l, "snake_out.alpha", &[1, tail, 1])?,
                    conv_out_g: bf16(l, "conv_out.weight_g", &[1, 1, 1])?,
                    conv_out_v: bf16(l, "conv_out.weight_v", &[1, tail, 7])?,
                    conv_out_b: bf16(l, "conv_out.bias", &[1])?,
                })
            })?;
        Ok(Self {
            flow,
            cond,
            vocoder,
        })
    }
}

#[cfg(test)]
mod tests;
