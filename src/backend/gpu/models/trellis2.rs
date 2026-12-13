use super::pixal3d::{Block, Kernels, Linear, dense, ptr, run_linear_f32};
use crate::backend::gpu::Device;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::contracts::view;
use crate::backend::gpu::ops::attention::flash::F32Attention;
use crate::backend::gpu::ops::attention::flash::F32Mask;
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::common::begin_fp16_batch;
use crate::backend::gpu::ops::common::flat;
use crate::backend::gpu::ops::common::run_fp16_fault;
use crate::backend::gpu::{CudaSlice, LaunchConfig, PushKernelArg};
use crate::models::pixal3d::FlowSpec;
use anyhow::{Context as _, Result, ensure};
use half::bf16;

/// Per-row rotary phases for the dense [dz, dy, dx] grid, stored interleaved
/// cos/sin [rows, dim]. Frequency-axis 0 is the slowest-varying grid
/// coordinate: the model builds rope_phases from meshgrid coords whose first
/// column is the slowest axis (sparse_structure_flow.py:108-113).
fn rope_freqs(freq_dim: usize) -> Vec<f32> {
    (0..freq_dim)
        .map(|i| (-10000f64.ln() as f32 * i as f32 / freq_dim as f32).exp())
        .collect()
}

/// Per-site rotary phases for sparse integer [z, y, x] coordinates, stored
/// interleaved cos/sin [sites, dim]. Frequency-axis 0 is the slowest grid
/// coordinate, matching the model's per-token phase buffer.
fn rope_phase_sites(coords: &[[i32; 3]], dim: usize, freq_dim: usize) -> Vec<f32> {
    let freqs = rope_freqs(freq_dim);
    let mut phase_values = vec![0f32; coords.len() * dim];
    for (row, c) in coords.iter().enumerate() {
        let site = [c[0] as f32, c[1] as f32, c[2] as f32];
        for pair in 0..dim / 2 {
            let base = row * dim + 2 * pair;
            if pair < 3 * freq_dim {
                let angle = site[pair / freq_dim] * freqs[pair % freq_dim];
                phase_values[base] = angle.cos();
                phase_values[base + 1] = angle.sin();
            } else {
                phase_values[base] = 1.0;
                phase_values[base + 1] = 0.0;
            }
        }
    }
    phase_values
}

fn trellis_f32_kept_names(num_blocks: usize) -> std::collections::BTreeSet<String> {
    let mut names = std::collections::BTreeSet::new();
    for name in [
        "input_layer",
        "out_layer",
        "t_embedder.mlp.0",
        "t_embedder.mlp.2",
        "adaLN_modulation.1",
    ] {
        names.insert(format!("{name}.weight"));
        names.insert(format!("{name}.bias"));
    }
    for index in 0..num_blocks {
        for name in [
            "norm2.weight",
            "norm2.bias",
            "modulation",
            "self_attn.q_rms_norm.gamma",
            "self_attn.k_rms_norm.gamma",
            "cross_attn.q_rms_norm.gamma",
            "cross_attn.k_rms_norm.gamma",
        ] {
            names.insert(format!("blocks.{index}.{name}"));
        }
    }
    names
}

fn encode_trellis_bf16_weight(name: &str, raw: &[u8], fp16_store: bool) -> Result<Vec<bf16>> {
    ensure!(
        raw.len().is_multiple_of(2),
        "{name}: BF16 weight is {} bytes",
        raw.len()
    );
    let mut values: Vec<bf16> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16::from_bits(u16::from_le_bytes(*b)))
        .collect();
    if fp16_store {
        crate::format::tensors::bf16_table_to_runtime_half(name, &mut values)?;
    }
    Ok(values)
}

fn encode_trellis_cond(cond: &[bf16], fp16_store: bool) -> Result<Vec<bf16>> {
    let mut values = cond.to_vec();
    if fp16_store {
        crate::format::tensors::bf16_table_to_runtime_half(
            "trellis2 flow conditioning",
            &mut values,
        )?;
    }
    Ok(values)
}

fn decode_trellis_capture(words: &[bf16], fp16_store: bool) -> Vec<f32> {
    if fp16_store {
        words
            .iter()
            .map(|b| half::f16::from_bits(b.to_bits()).to_f32())
            .collect()
    } else {
        words.iter().map(|b| f32::from(*b)).collect()
    }
}

pub struct TrellisSsFlow {
    device: Device,
    kernels: Kernels,
    _weights: super::pixal3d::FlowWeights<bf16>,
    _float_weights: super::pixal3d::FlowWeights<f32>,
    blocks: Vec<Block<bf16>>,
    input: Linear<f32>,
    output: Linear<f32>,
    time: [Linear<f32>; 3],
    flash: F32Attention,
    self_q32: CudaSlice<f32>,
    self_k32: CudaSlice<f32>,
    self_v32: CudaSlice<f32>,
    self_out32: CudaSlice<f32>,
    cross: F32Attention,
    cross_q32: CudaSlice<f32>,
    cross_k32: CudaSlice<f32>,
    cross_v32: CudaSlice<f32>,
    cross_out32: CudaSlice<f32>,
    rows: usize,
    context_rows: usize,
    heads: usize,
    dim: usize,
    width: usize,
    cond_width: usize,
    in_channels: usize,
    feed_forward: usize,
    phases: cudarc::driver::CudaSlice<f32>,
    context: cudarc::driver::CudaSlice<bf16>,
    hidden: cudarc::driver::CudaSlice<bf16>,
    norm: cudarc::driver::CudaSlice<bf16>,
    projected: cudarc::driver::CudaSlice<bf16>,
    qkv: cudarc::driver::CudaSlice<bf16>,
    q: cudarc::driver::CudaSlice<bf16>,
    k: cudarc::driver::CudaSlice<bf16>,
    v: cudarc::driver::CudaSlice<bf16>,
    kn: cudarc::driver::CudaSlice<bf16>,
    attention: cudarc::driver::CudaSlice<bf16>,
    block_mod: cudarc::driver::CudaSlice<bf16>,
    cross_kv: cudarc::driver::CudaSlice<bf16>,
    cross_k: cudarc::driver::CudaSlice<bf16>,
    cross_v: cudarc::driver::CudaSlice<bf16>,
    cross_kn: cudarc::driver::CudaSlice<bf16>,
    ff: cudarc::driver::CudaSlice<bf16>,
    input_x: CudaSlice<f32>,
    time_embed: cudarc::driver::CudaSlice<f32>,
    mods: cudarc::driver::CudaSlice<bf16>,
    time_out: cudarc::driver::CudaSlice<f32>,
    identity: CudaSlice<u32>,
    outer: CudaSlice<f32>,
    velocity_out: CudaSlice<f32>,
    time_freq: CudaSlice<f32>,
    time_row0: CudaSlice<f32>,
    time_row1: CudaSlice<f32>,
    time_row2: CudaSlice<f32>,
    capture: Vec<CudaSlice<bf16>>,
}

impl TrellisSsFlow {
    /// Loads a flow on the dense [16, 16, 16] sparse-structure grid.
    pub fn load(
        device: &Device,
        blas: &mut Blas,
        checkpoint: &std::path::Path,
        context_rows: usize,
        limit: usize,
    ) -> Result<Self> {
        let mut sites = Vec::with_capacity(4096);
        for z in 0..16i32 {
            for y in 0..16i32 {
                for x in 0..16i32 {
                    sites.push([z, y, x]);
                }
            }
        }
        Self::load_flow(device, blas, checkpoint, &sites, context_rows, limit, true)
    }

    /// Loads a published TRELLIS.2 flow over sparse [z, y, x] sites. The
    /// sibling config must declare the published DIT family; windowed
    /// attention fields are rejected (the definition compiles full
    /// attention only for these checkpoints).
    pub fn load_flow(
        device: &Device,
        blas: &mut Blas,
        checkpoint: &std::path::Path,
        sites: &[[i32; 3]],
        context_rows: usize,
        limit: usize,
        sampling_guided: bool,
    ) -> Result<Self> {
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(checkpoint.with_extension("json"))?)?;
        let args = &config["args"];
        ensure!(
            config["name"] == "SparseStructureFlowModel" || config["name"] == "SLatFlowModel",
            "unsupported flow model family"
        );
        ensure!(
            args.get("attn_mode").is_none()
                && args.get("window_size").is_none()
                && args.get("shift_window").is_none(),
            "windowed attention config not supported"
        );
        let read = |name: &str| -> Result<usize> {
            usize::try_from(args[name].as_u64().context("flow config field missing")?)
                .context("flow config field overflow")
        };
        let spec = FlowSpec {
            resolution: read("resolution")?,
            in_channels: read("in_channels")?,
            out_channels: read("out_channels")?,
            model_channels: 1536,
            cond_channels: 1024,
            num_blocks: 30,
            num_heads: 12,
            mlp_ratio: 5.3334,
            pe_mode: "rope".into(),
            share_mod: true,
            qk_rms_norm: true,
            qk_rms_norm_cross: true,
            image_attn_mode: "full".into(),
            dtype: "bfloat16".into(),
            proj_in_channels: None,
        };
        ensure!(
            args["model_channels"] == 1536
                && args["cond_channels"] == 1024
                && args["num_blocks"] == 30
                && args["num_heads"] == 12
                && args["mlp_ratio"] == 5.3334
                && args["pe_mode"] == "rope"
                && args["share_mod"] == true
                && args["qk_rms_norm"] == true
                && args["qk_rms_norm_cross"] == true
                && args["dtype"] == "bfloat16",
            "flow config differs from the published DIT family"
        );
        ensure!(
            !sites.is_empty() && sites.iter().all(|c| c.iter().all(|&v| v >= 0)),
            "flow sites must be non-negative"
        );
        device.finish_upload()?;
        let (free_before, total) = device.ctx.mem_get_info()?;
        let used_before = device.memory_used()?;
        ensure!(
            limit > 0 && limit <= total,
            "invalid TRELLIS.2 SS flow device limit"
        );
        let mapped = crate::format::checkpoint::MappedCheckpoint::open_component(
            checkpoint
                .parent()
                .context("SS checkpoint parent missing")?,
            checkpoint
                .file_stem()
                .and_then(|s| s.to_str())
                .context("SS checkpoint stem missing")?,
        )?;
        let fp16_store = device.info.arch.fp16_stored_half();
        let f32_kept = trellis_f32_kept_names(spec.num_blocks);
        let mut bf = super::pixal3d::FlowWeights::<bf16>::new();
        let mut fp = super::pixal3d::FlowWeights::<f32>::new();
        for (name, tensor) in mapped.component_tensors()? {
            let raw = tensor.data;
            match tensor.dtype.as_str() {
                "BF16" => {
                    if f32_kept.contains(&name) {
                        ensure!(
                            raw.len().is_multiple_of(2),
                            "{name}: BF16 weight is {} bytes",
                            raw.len()
                        );
                        let values: Vec<f32> = raw
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|b| f32::from(bf16::from_bits(u16::from_le_bytes(*b))))
                            .collect();
                        ensure!(
                            values.iter().all(|v| v.is_finite()),
                            "non-finite weight: {name}"
                        );
                        fp.insert(name.clone(), device.stream.clone_htod(&values)?);
                    } else {
                        let values = encode_trellis_bf16_weight(&name, raw, fp16_store)?;
                        bf.insert(name.clone(), device.stream.clone_htod(&values)?);
                    }
                }
                "F32" => {
                    let values: Vec<_> = raw
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| f32::from_le_bytes(*b))
                        .collect();
                    fp.insert(name.clone(), device.stream.clone_htod(&values)?);
                }
                other => anyhow::bail!("unexpected SS flow tensor dtype {other}: {name}"),
            }
        }
        for name in &f32_kept {
            ensure!(fp.contains_key(name), "SS tensor missing: {name}");
        }
        let h = spec.model_channels;
        let rows = sites.len();
        let mut blocks = Vec::with_capacity(spec.num_blocks);
        for index in 0..spec.num_blocks {
            let p = format!("blocks.{index}");
            let linear = |fp: &super::pixal3d::FlowWeights<bf16>, name: &str, output, input| {
                Linear::bind(fp, device, &format!("{p}.{name}"), [output, input])
            };
            let weight = |fp: &super::pixal3d::FlowWeights<f32>, name: &str| {
                ptr(&fp[&format!("{p}.{name}")], device)
            };
            let block = Block {
                qkv: linear(&bf, "self_attn.to_qkv", 3 * h, h)?,
                self_out: linear(&bf, "self_attn.to_out", h, h)?,
                cross_q: linear(&bf, "cross_attn.to_q", h, h)?,
                cross_kv: linear(&bf, "cross_attn.to_kv", 2 * h, spec.cond_channels)?,
                cross_out: linear(&bf, "cross_attn.to_out", h, h)?,
                projection: None,
                fc1: linear(&bf, "mlp.mlp.0", spec.feed_forward_width(), h)?,
                fc2: linear(&bf, "mlp.mlp.2", h, spec.feed_forward_width())?,
                norm_weight: weight(&fp, "norm2.weight"),
                norm_bias: weight(&fp, "norm2.bias"),
                modulation: weight(&fp, "modulation"),
                gamma: [
                    weight(&fp, "self_attn.q_rms_norm.gamma"),
                    weight(&fp, "self_attn.k_rms_norm.gamma"),
                    weight(&fp, "cross_attn.q_rms_norm.gamma"),
                    weight(&fp, "cross_attn.k_rms_norm.gamma"),
                ],
            };
            for l in [
                &block.qkv,
                &block.self_out,
                &block.cross_q,
                &block.cross_out,
                &block.fc1,
                &block.fc2,
            ] {
                blas.prepare_biased_reference(
                    rows as u32,
                    l.weight.shape[0],
                    l.weight.shape[1],
                    l.bias,
                    crate::backend::gpu::ops::linear::LinearBiasMode::BeforeOutputRound,
                )?;
            }
            blas.prepare_biased_reference(
                context_rows as u32,
                block.cross_kv.weight.shape[0],
                block.cross_kv.weight.shape[1],
                block.cross_kv.bias,
                crate::backend::gpu::ops::linear::LinearBiasMode::BeforeOutputRound,
            )?;
            blocks.push(block);
        }
        let input = Linear::bind(&fp, device, "input_layer", [h, spec.in_channels])?;
        let output = Linear::bind(&fp, device, "out_layer", [spec.out_channels, h])?;
        let time = [
            Linear::bind(&fp, device, "t_embedder.mlp.0", [h, 256])?,
            Linear::bind(&fp, device, "t_embedder.mlp.2", [h, h])?,
            Linear::bind(&fp, device, "adaLN_modulation.1", [6 * h, h])?,
        ];
        let kernels = Kernels::load::<bf16>(device, &spec)?;
        let heads = spec.num_heads;
        let dim = h / heads;
        let freq_dim = dim / 2 / 3;
        let phases = device
            .stream
            .clone_htod(&rope_phase_sites(sites, dim, freq_dim))?;
        // The F32 attention cubin modules load here, before the budget
        // split, so their bytes are counted in the measured allocation.
        let _attention_modules = (
            crate::backend::gpu::cubin::module(&device.ctx, "sample")?,
            crate::backend::gpu::cubin::module(&device.ctx, "vision_ops")?,
        );
        let feed_forward = spec.feed_forward_width();
        // Live set in bytes: F32 seven rows-wide arrays, the staged input,
        // two context-wide, the time buffers, three time rows, 128 frequencies,
        // and the velocity output; BF16 fourteen rows-wide arrays including the
        // QKV and feed-forward tails, five context-wide arrays, the conditioning
        // context and the two modulation vectors; the u32 identity row.
        let live = 4
            * (rows * h * 7
                + rows * spec.in_channels
                + context_rows * h * 2
                + 6 * h
                + 256
                + rows * spec.out_channels)
            + 2 * (rows * (h * 14 + feed_forward)
                + context_rows * (h * 5 + spec.cond_channels)
                + 12 * h)
            + 4 * rows
            + 4 * (3 * h + 128);
        let state_channels = if spec.in_channels > 32 {
            spec.in_channels - 32
        } else {
            spec.in_channels
        };
        let live = live + sampler_live_bytes(rows, state_channels, sampling_guided);
        let remaining = device.workspace_budget(free_before, used_before, limit, live)?;
        let self_geometry = [
            heads as u32,
            rows as u32,
            rows as u32,
            dim as u32,
            dim as u32,
        ];
        let cross_geometry = [
            heads as u32,
            rows as u32,
            context_rows as u32,
            dim as u32,
            dim as u32,
        ];
        // Both attention workspaces divide the budget remaining after the
        // live arrays and the sampler set, half each, capped at the full
        // 128-query tile; the self-attention workspace takes the surplus.
        let (cross_workspace, self_workspace) =
            attention_workspace_split(remaining, self_geometry, cross_geometry)?;
        let cross = F32Attention::new(device.stream.clone(), cross_geometry, cross_workspace)?;
        let alloc = |n: usize| -> Result<cudarc::driver::CudaSlice<bf16>> {
            Ok(device.stream.alloc_zeros(n)?)
        };
        let flash = F32Attention::new(device.stream.clone(), self_geometry, self_workspace)?;
        println!(
            "TRELLIS2_SS_PLACEMENT self_tile={} cross_tile={}",
            flash.tile(),
            cross.tile()
        );
        let self_ = Self {
            device: device.clone(),
            kernels,
            _weights: bf,
            _float_weights: fp,
            blocks,
            input,
            output,
            time,
            flash,
            self_q32: device.stream.alloc_zeros(rows * h)?,
            self_k32: device.stream.alloc_zeros(rows * h)?,
            self_v32: device.stream.alloc_zeros(rows * h)?,
            self_out32: device.stream.alloc_zeros(rows * h)?,
            cross,
            cross_q32: device.stream.alloc_zeros(rows * h)?,
            cross_k32: device.stream.alloc_zeros(context_rows * h)?,
            cross_v32: device.stream.alloc_zeros(context_rows * h)?,
            cross_out32: device.stream.alloc_zeros(rows * h)?,
            rows,
            context_rows,
            heads,
            dim,
            width: h,
            cond_width: spec.cond_channels,
            in_channels: spec.in_channels,
            feed_forward,
            phases,
            context: device
                .stream
                .alloc_zeros(context_rows * spec.cond_channels)?,
            hidden: alloc(rows * h)?,
            norm: alloc(rows * h)?,
            projected: alloc(rows * h)?,
            qkv: alloc(rows * 3 * h)?,
            q: alloc(rows * h)?,
            k: alloc(rows * h)?,
            v: alloc(rows * h)?,
            kn: alloc(rows * h)?,
            attention: alloc(rows * h)?,
            block_mod: alloc(6 * h)?,
            cross_kv: alloc(context_rows * 2 * h)?,
            cross_k: alloc(context_rows * h)?,
            cross_v: alloc(context_rows * h)?,
            cross_kn: alloc(context_rows * h)?,
            ff: alloc(rows * feed_forward)?,
            input_x: device.stream.alloc_zeros(rows * spec.in_channels)?,
            time_embed: device.stream.alloc_zeros(256)?,
            mods: alloc(6 * h)?,
            time_out: device.stream.alloc_zeros(6 * h)?,
            identity: {
                let values: Vec<u32> = vec![0u32; rows];
                device.stream.clone_htod(&values)?
            },
            outer: device.stream.alloc_zeros(rows * h)?,
            velocity_out: device.stream.alloc_zeros(rows * spec.out_channels)?,
            time_freq: {
                let half = 128usize;
                let freqs: Vec<f32> = (0..half)
                    .map(|i| (-10000f64.ln() as f32 * i as f32 / half as f32).exp())
                    .collect();
                device.stream.clone_htod(&freqs)?
            },
            time_row0: device.stream.alloc_zeros(h)?,
            time_row1: device.stream.alloc_zeros(h)?,
            time_row2: device.stream.alloc_zeros(h)?,
            capture: (0..3)
                .map(|_| alloc(rows * h))
                .collect::<Result<Vec<_>>>()?,
        };
        let (free_after, _) = device.ctx.mem_get_info()?;
        // One pool shared with the host: the bytes this load allocated from the default memory pool.
        let used = if device.unified_pool()? {
            device.stream.synchronize()?;
            device.memory_used()?.saturating_sub(used_before)
        } else {
            free_before - free_after
        };
        ensure!(
            used <= limit,
            "SS flow used {used} device bytes under a {limit}-byte whole-request limit"
        );
        Ok(self_)
    }
}

impl TrellisSsFlow {
    fn compute_time(&mut self, blas: &Blas, t: f32) -> Result<()> {
        let d = &self.device;
        let batch = begin_fp16_batch(d.info.arch.fp16_stored_half(), &d.stream)?;
        let h = self.width;
        let half = 128usize;
        let times = [t];
        let times = d.stream.clone_htod(&times)?;
        unsafe {
            d.stream
                .launch_builder(&self.kernels.sinusoid)
                .arg(&times)
                .arg(&self.time_freq)
                .arg(&self.time_embed)
                .arg(&1u32)
                .arg(&(half as u32))
                .arg(&0i32)
                .launch(flat(half * 2))?;
        }
        run_linear_f32(
            d,
            blas,
            &self.kernels,
            self.time[0],
            1,
            [ptr(&self.time_embed, d), ptr(&self.time_row0, d)],
            true,
        )?;
        run_linear_f32(
            d,
            blas,
            &self.kernels,
            self.time[1],
            1,
            [ptr(&self.time_row0, d), ptr(&self.time_row1, d)],
            false,
        )?;
        unsafe {
            d.stream
                .launch_builder(&self.kernels.silu)
                .arg(&self.time_row1)
                .arg(&self.time_row2)
                .arg(&self.time_row1)
                .arg(&(h as u32))
                .arg(&(h as u32))
                .launch(flat(h))?;
        }
        run_linear_f32(
            d,
            blas,
            &self.kernels,
            self.time[2],
            1,
            [ptr(&self.time_row1, d), ptr(&self.time_out, d)],
            false,
        )?;
        self.kernels
            .cast(d, ptr(&self.time_out, d), ptr(&self.mods, d), 6 * h)?;
        batch.finish()?;
        Ok(())
    }

    fn modulate(&self, values: u64, modulation: u64, part: usize) -> Result<()> {
        let h = self.width;
        let shift = modulation + (part * h * std::mem::size_of::<bf16>()) as u64;
        let scale = shift + (h * std::mem::size_of::<bf16>()) as u64;
        run_fp16_fault(
            &self.kernels.modulate_fault,
            &self.device.stream,
            || unsafe {
                self.device
                    .stream
                    .launch_builder(&self.kernels.modulate)
                    .arg(&values)
                    .arg(&shift)
                    .arg(&scale)
                    .arg(&self.identity)
                    .arg(&values)
                    .arg(&(self.rows as i32))
                    .arg(&(h as i32))
                    .arg(&((6 * h) as u64))
                    .arg(&1u32)
                    .launch(LaunchConfig {
                        grid_dim: (self.rows as u32, h.div_ceil(256) as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                Ok(())
            },
        )
    }

    fn gated_add(&self, values: u64, modulation: u64, part: usize) -> Result<()> {
        let h = self.width;
        let gate = modulation + (part * h * std::mem::size_of::<bf16>()) as u64;
        run_fp16_fault(
            &self.kernels.modulate_fault,
            &self.device.stream,
            || unsafe {
                self.device
                    .stream
                    .launch_builder(&self.kernels.gated)
                    .arg(&self.hidden)
                    .arg(&values)
                    .arg(&gate)
                    .arg(&self.identity)
                    .arg(&(self.rows as i32))
                    .arg(&(h as i32))
                    .arg(&((6 * h) as u64))
                    .arg(&1u32)
                    .launch(LaunchConfig {
                        grid_dim: (self.rows as u32, h.div_ceil(256) as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                Ok(())
            },
        )
    }

    fn block(&mut self, blas: &Blas, index: usize) -> Result<()> {
        let d = &self.device;
        let n = self.rows;
        let h = self.width;
        let heads = self.heads;
        let dim = self.dim;
        let ff = self.feed_forward;
        let b = &self.blocks[index];
        let k = &self.kernels;
        let hidden = ptr(&self.hidden, d);
        let norm = ptr(&self.norm, d);
        let projected = ptr(&self.projected, d);
        let q = ptr(&self.q, d);
        let key = ptr(&self.k, d);
        let value = ptr(&self.v, d);
        let kn = ptr(&self.kn, d);
        let attention = ptr(&self.attention, d);
        let bm = ptr(&self.block_mod, d);
        k.add_modulation(d, ptr(&self.mods, d), b.modulation, bm, 6 * h)?;
        k.norm(d, hidden, norm, [n, h], [0, 0], (1e-6, false))?;
        self.modulate(norm, bm, 0)?;
        b.qkv.run(blas, n, norm, ptr(&self.qkv, d))?;
        k.unpack(d, ptr(&self.qkv, d), [q, key, value], n, 3)?;
        k.l2(d, q, q, b.gamma[0], n, false)?;
        k.l2(d, key, kn, b.gamma[1], n, true)?;
        k.rope_qk(d, q, kn, &self.phases, n)?;
        k.upcast(d, q, ptr(&self.self_q32, d), n * h)?;
        k.upcast(d, kn, ptr(&self.self_k32, d), n * h)?;
        k.upcast(d, value, ptr(&self.self_v32, d), n * h)?;
        let q32 = view(
            &self.self_q32,
            &d.stream,
            0,
            [heads as u32, n as u32, dim as u32],
            [dim as u64, h as u64, 1],
        )?;
        let k32 = dense(&self.self_k32, d, [heads as u32, n as u32, dim as u32])?;
        let v32 = dense(&self.self_v32, d, [heads as u32, n as u32, dim as u32])?;
        let s_out32 = view(
            &self.self_out32,
            &d.stream,
            0,
            [heads as u32, n as u32, dim as u32],
            [dim as u64, h as u64, 1],
        )?;
        self.flash.run(
            blas,
            q32,
            k32,
            v32,
            &mut TensorMut(s_out32),
            F32Mask {
                causal: false,
                valid_keys: n as u32,
                query_base: 0,
                window: 0,
            },
        )?;
        k.cast(d, ptr(&self.self_out32, d), attention, n * h)?;
        b.self_out.run(blas, n, attention, projected)?;
        self.gated_add(projected, bm, 2)?;
        k.norm(
            d,
            hidden,
            norm,
            [n, h],
            [b.norm_weight, b.norm_bias],
            (1e-6, false),
        )?;
        b.cross_q.run(blas, n, norm, q)?;
        b.cross_kv.run(
            blas,
            self.context_rows,
            ptr(&self.context, d),
            ptr(&self.cross_kv, d),
        )?;
        k.unpack(
            d,
            ptr(&self.cross_kv, d),
            [0, ptr(&self.cross_k, d), ptr(&self.cross_v, d)],
            self.context_rows,
            2,
        )?;
        k.l2(d, q, q, b.gamma[2], n, false)?;
        k.l2(
            d,
            ptr(&self.cross_k, d),
            ptr(&self.cross_kn, d),
            b.gamma[3],
            self.context_rows,
            true,
        )?;
        k.upcast(d, q, ptr(&self.cross_q32, d), n * h)?;
        k.upcast(
            d,
            ptr(&self.cross_kn, d),
            ptr(&self.cross_k32, d),
            self.context_rows * h,
        )?;
        k.upcast(
            d,
            ptr(&self.cross_v, d),
            ptr(&self.cross_v32, d),
            self.context_rows * h,
        )?;
        let q32 = view(
            &self.cross_q32,
            &d.stream,
            0,
            [heads as u32, n as u32, dim as u32],
            [dim as u64, h as u64, 1],
        )?;
        let k32 = dense(
            &self.cross_k32,
            d,
            [heads as u32, self.context_rows as u32, dim as u32],
        )?;
        let v32 = dense(
            &self.cross_v32,
            d,
            [heads as u32, self.context_rows as u32, dim as u32],
        )?;
        let out32 = view(
            &self.cross_out32,
            &d.stream,
            0,
            [heads as u32, n as u32, dim as u32],
            [dim as u64, h as u64, 1],
        )?;
        self.cross.run(
            blas,
            q32,
            k32,
            v32,
            &mut TensorMut(out32),
            F32Mask {
                causal: false,
                valid_keys: self.context_rows as u32,
                query_base: 0,
                window: 0,
            },
        )?;
        k.cast(d, ptr(&self.cross_out32, d), attention, n * h)?;
        b.cross_out.run(blas, n, attention, projected)?;
        k.residual(d, hidden, projected, n * h)?;
        k.norm(d, hidden, norm, [n, h], [0, 0], (1e-6, false))?;
        self.modulate(norm, bm, 3)?;
        b.fc1.run(blas, n, norm, ptr(&self.ff, d))?;
        k.gelu(d, ptr(&self.ff, d), n, ff)?;
        b.fc2.run(blas, n, ptr(&self.ff, d), projected)?;
        self.gated_add(projected, bm, 5)?;
        Ok(())
    }

    /// Host staging: x rows, context, and the time modulation (definition
    /// sparse_structure_flow.py:224-241); no device compute, safe outside graphs.
    pub fn stage(&mut self, blas: &Blas, x_f32: &[f32], t: f32, cond: &[bf16]) -> Result<()> {
        ensure!(
            x_f32.len() == self.rows * self.in_channels
                && cond.len() == self.context_rows * self.cond_width,
            "flow input extent mismatch"
        );
        let d = &self.device;
        let batch = begin_fp16_batch(d.info.arch.fp16_stored_half(), &d.stream)?;
        let n = self.rows;
        let h = self.width;
        d.stream
            .memcpy_htod(x_f32, &mut self.input_x)
            .map_err(anyhow::Error::from)?;
        if d.info.arch.fp16_stored_half() {
            let converted = encode_trellis_cond(cond, true)?;
            d.stream
                .memcpy_htod(&converted, &mut self.context)
                .map_err(anyhow::Error::from)?;
        } else {
            d.stream
                .memcpy_htod(cond, &mut self.context)
                .map_err(anyhow::Error::from)?;
        }
        run_linear_f32(
            d,
            blas,
            &self.kernels,
            self.input,
            n,
            [ptr(&self.input_x, d), ptr(&self.self_q32, d)],
            false,
        )?;
        self.kernels
            .cast(d, ptr(&self.self_q32, d), ptr(&self.hidden, d), n * h)?;
        self.compute_time(blas, t)?;
        batch.finish()?;
        Ok(())
    }

    pub fn compute(&mut self, blas: &Blas, captured_blocks: &[usize]) -> Result<()> {
        ensure_captured_blocks(captured_blocks, self.blocks.len(), self.capture.len())?;
        let batch = begin_fp16_batch(
            self.device.info.arch.fp16_stored_half(),
            &self.device.stream,
        )?;
        let mut slot = 0usize;
        for index in 0..self.blocks.len() {
            self.block(blas, index)?;
            if captured_blocks.contains(&index) {
                self.device
                    .stream
                    .memcpy_dtod(&self.hidden, &mut self.capture[slot])
                    .map_err(anyhow::Error::from)?;
                slot += 1;
            }
        }
        batch.finish()?;
        ensure!(slot == captured_blocks.len(), "capture slot mismatch");
        Ok(())
    }

    /// Host readback: unit-normed F32 rows through the out layer (velocity).
    pub fn read_velocity(&mut self, blas: &Blas) -> Result<Vec<f32>> {
        let d = &self.device;
        let n = self.rows;
        let h = self.width;
        self.kernels
            .upcast(d, ptr(&self.hidden, d), ptr(&self.outer, d), n * h)?;
        self.kernels.norm(
            d,
            ptr(&self.outer, d),
            ptr(&self.outer, d),
            [n, h],
            [0, 0],
            (1e-5, true),
        )?;
        run_linear_f32(
            d,
            blas,
            &self.kernels,
            self.output,
            n,
            [ptr(&self.outer, d), ptr(&self.velocity_out, d)],
            false,
        )?;
        Ok(self.device.stream.clone_dtoh(&self.velocity_out)?.to_vec())
    }

    pub fn read_capture(&self, captured_blocks: &[usize]) -> Result<Vec<Vec<f32>>> {
        ensure_captured_blocks(captured_blocks, self.blocks.len(), self.capture.len())?;
        let fp16_store = self.device.info.arch.fp16_stored_half();
        let mut out = Vec::with_capacity(captured_blocks.len());
        for (slot, _block) in captured_blocks.iter().enumerate() {
            let host = self.device.stream.clone_dtoh(&self.capture[slot])?;
            out.push(decode_trellis_capture(&host, fp16_store));
        }
        Ok(out)
    }

    pub fn velocity(
        &mut self,
        blas: &Blas,
        x_f32: &[f32],
        t: f32,
        cond: &[bf16],
        captured_blocks: &[usize],
    ) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
        self.stage(blas, x_f32, t, cond)?;
        self.compute(blas, captured_blocks)?;
        let velocity = self.read_velocity(blas)?;
        let blocks = self.read_capture(captured_blocks)?;
        Ok((velocity, blocks))
    }

    /// Euler interval-CFG sampling on the published 12-step schedule
    /// (sigma_min 1e-5). The stage parameters select the published
    /// configuration: SS dense rescale_t 5.0 / rescale 0.7, shape SLAT
    /// sparse rescale_t 3.0 / rescale 0.5, both guided at 7.5 inside
    /// [0.6, 1.0] with the unguided branch conditioning on a zero context;
    /// texture runs strength 1.0: single-branch with the shape latent
    /// appended to the flow input channels.
    pub fn sample(
        &mut self,
        blas: &Blas,
        noise: &[f32],
        cond: &[bf16],
        stage: StageSampling<'_>,
        record_states: bool,
    ) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
        let concat_width = stage.concat.map_or(0, |concat| concat.len() / self.rows);
        let state_channels = self.in_channels - concat_width;
        ensure!(
            concat_width == 0 || concat_width == 32,
            "flow sample concat width {concat_width} is not the published 32"
        );
        ensure!(
            noise.len() == self.rows * state_channels
                && cond.len() == self.context_rows * self.cond_width,
            "flow sample extent mismatch"
        );
        let negative = vec![bf16::from_f32(0.0); cond.len()];
        let times = super::pixal3d::schedule(stage.sparse, 12);
        let mut sampler = super::pixal3d::Sampler::new(&self.device, noise, stage.guided)?;
        let mut states = Vec::new();
        for step in 0..12 {
            let t = times[step];
            let state: Vec<f32> = self.device.stream.clone_dtoh(&sampler.state)?.to_vec();
            let input = stage.concat.map_or_else(
                || state.clone(),
                |concat| {
                    let mut input = vec![0f32; self.rows * self.in_channels];
                    for row in 0..self.rows {
                        for channel in 0..state_channels {
                            input[row * self.in_channels + channel] =
                                state[row * state_channels + channel];
                        }
                        for channel in 0..concat_width {
                            input[row * self.in_channels + state_channels + channel] =
                                f32::from(concat[row * concat_width + channel]);
                        }
                    }
                    input
                },
            );
            let (positive, _) = self.velocity(blas, &input, (1000.0 * t) as f32, cond, &[])?;
            self.device
                .stream
                .memcpy_htod(&positive, &mut sampler.positive)
                .map_err(anyhow::Error::from)?;
            if stage.guided && (0.6..=1.0).contains(&t) {
                let (unguided, _) =
                    self.velocity(blas, &input, (1000.0 * t) as f32, &negative, &[])?;
                let branch = sampler
                    .negative
                    .as_mut()
                    .context("CFG branch buffer missing")?;
                self.device
                    .stream
                    .memcpy_htod(&unguided, branch)
                    .map_err(anyhow::Error::from)?;
            }
            sampler.step(&self.device, t, times[step + 1], stage.sparse)?;
            if record_states {
                states.push(self.device.stream.clone_dtoh(&sampler.state)?.to_vec());
            }
        }
        let final_state: Vec<f32> = self.device.stream.clone_dtoh(&sampler.state)?.to_vec();
        Ok((final_state, states))
    }
}

/// Stage configuration for [`TrellisSsFlow::sample`]: the dense SS stage and
/// the sparse SLAT stages differ in the schedule warp (rescale_t 5.0 vs 3.0)
/// and the guidance-rescale factor bound to the sampler's sparse flag, the
/// texture stage runs single-branch (guidance strength 1.0) with the shape
/// latent occupying the upper 32 flow input channels.
pub struct StageSampling<'a> {
    pub sparse: bool,
    pub guided: bool,
    pub concat: Option<&'a [bf16]>,
}

/// Stage output affine from the pipeline's shape/tex _slat_normalization:
/// slat = state * std + mean per channel.
pub fn normalize_slat(state: &[f32], mean: &[f32], std: &[f32]) -> Vec<f32> {
    let channels = mean.len();
    state
        .chunks(channels)
        .flat_map(|row| {
            row.iter()
                .zip(std)
                .zip(mean)
                .map(|((value, scale), shift)| value * scale + shift)
        })
        .collect()
}

/// Sampler live set for a sampling stage: state, positive and velocity
/// always; the CFG negative, x0, positive-x0 buffers and the two std
/// scalars when guided. Bytes, F32.
fn sampler_live_bytes(rows: usize, channels: usize, guided: bool) -> usize {
    let buffers = if guided { 6 } else { 3 };
    let scalars = usize::from(guided) * 2;
    4 * (rows * channels * buffers + scalars)
}

/// Both attention workspaces divide the remaining budget half each, capped
/// at the full 128-query tile; self-attention takes the cross surplus.
fn attention_workspace_split(
    remaining: usize,
    self_geometry: [u32; 5],
    cross_geometry: [u32; 5],
) -> Result<(usize, usize)> {
    let cross_workspace = F32Attention::required_bytes(cross_geometry)?.min(remaining / 2);
    let self_workspace =
        F32Attention::required_bytes(self_geometry)?.min(remaining - cross_workspace);
    Ok((cross_workspace, self_workspace))
}

/// Philox counter-stream ids for the four stage noise draws of one
/// request: sparse structure, low-resolution shape, high-resolution shape,
/// texture. Each (seed, stream) pair is a distinct counter range.
pub const TRELLIS_NOISE_STREAMS: [u64; 4] = [1, 2, 3, 4];

/// An image-to-mesh request on the published default pipeline
/// (1024_cascade): the model and DINOv3 directories, an RGBA image with the
/// background already removed, and the request seed for the four noise
/// draws. The device and every stage resource are owned by the call; one
/// stage is resident at a time under the whole-request limit derived at
/// setup.
pub struct TrellisTo3d<'a> {
    pub model: &'a std::path::Path,
    pub dino: &'a std::path::Path,
    pub runtime: &'a std::path::Path,
    pub rgba: &'a [u8],
    /// [height, width].
    pub dimensions: [usize; 2],
    pub seed: u64,
    /// CUDA device ordinal.
    pub device: usize,
}

/// The decoded mesh: world-space vertices [rows, 3], triangle indices
/// [faces, 3] with winding retained, per-vertex material [rows, 6]
/// (R, G, B, metallic, roughness, alpha) in the pipeline's output space,
/// and the resolved resolution.
pub struct TrellisMesh {
    pub vertices: Vec<f32>,
    pub faces: Vec<i32>,
    pub material: Vec<f32>,
    pub resolution: u32,
}

pub(crate) fn philox_normals(
    device: &crate::backend::gpu::Device,
    seed: u64,
    stream: u64,
    count: usize,
) -> Result<Vec<f32>> {
    let noise = device.stream.alloc_zeros::<f32>(count)?;
    unsafe {
        device
            .stream
            .launch_builder(
                &crate::backend::gpu::cubin::module(&device.ctx, "sample")?
                    .load_function("philox_normal_f32")?,
            )
            .arg(&seed)
            .arg(&stream)
            .arg(&noise)
            .arg(&i64::try_from(count)?)
            .launch(crate::backend::gpu::ops::common::flat(count.div_ceil(4)))?;
    }
    Ok(device.stream.clone_dtoh(&noise)?.to_vec())
}

impl TrellisTo3d<'_> {
    pub fn run(&self) -> Result<TrellisMesh> {
        let device = crate::backend::gpu::Device::new(self.device)?;
        let ops = crate::backend::gpu::ops::common::Ops::new(&device.ctx)?;
        let mut blas = Blas::new(
            &device,
            &ops,
            self.runtime,
            std::rc::Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
                false,
                "TRELLIS.2 image to mesh".into(),
            )),
        )?;
        let (free, total) = device.ctx.mem_get_info()?;
        let limit = (total - total / 8).saturating_sub(total - free);
        let pipeline: serde_json::Value =
            serde_json::from_slice(&std::fs::read(self.model.join("pipeline.json"))?)?;
        let models = &pipeline["args"]["models"];
        ensure!(
            pipeline["args"]["default_pipeline_type"] == "1024_cascade",
            "the published default pipeline changed"
        );
        let checkpoint = |key: &str| -> Result<std::path::PathBuf> {
            Ok(self.model.join(format!(
                "ckpts/{}.safetensors",
                models[key]
                    .as_str()
                    .context("pipeline model entry missing")?
                    .trim_start_matches("ckpts/")
            )))
        };
        let (processed, crop) = crate::backend::TrellisImageConditioner::preprocess_rgba(
            self.rgba,
            [self.dimensions[0], self.dimensions[1], 4],
            1.0,
        )?;
        let mut conditioning = |side: u32| -> Result<(Vec<bf16>, usize)> {
            let mut conditioner = crate::backend::TrellisImageConditioner::load(
                &device,
                &mut blas,
                self.dino,
                side,
                &[],
                limit,
            )?;
            let chw = crate::backend::TrellisImageConditioner::prepare_chw(
                &processed,
                [crop[0], crop[1], 3],
                side,
            )?;
            let stages = conditioner.encode_stages(&blas, &chw, &[])?;
            let tokens = stages.features.len() / 1024;
            Ok((
                stages.features.iter().map(|v| bf16::from_f32(*v)).collect(),
                tokens,
            ))
        };
        let (cond_512, ss_tokens) = conditioning(512)?;
        let (cond_1024, hr_tokens) = conditioning(1024)?;
        ensure!(
            ss_tokens == 1029 && hr_tokens == 4101,
            "conditioning token count mismatch"
        );
        let normalization = |kind: &str| -> Result<(Vec<f32>, Vec<f32>)> {
            let entry = &pipeline["args"][format!("{kind}_slat_normalization")];
            let read = |key: &str| -> Result<Vec<f32>> {
                entry[key]
                    .as_array()
                    .context("normalization entry missing")?
                    .iter()
                    .map(|v| Ok(v.as_f64().context("normalization value")? as f32))
                    .collect()
            };
            Ok((read("mean")?, read("std")?))
        };
        let (shape_mean, shape_std) = normalization("shape")?;
        let (tex_mean, tex_std) = normalization("tex")?;
        // Sparse-structure stage: the drawn flat sequence is the definition's
        // channel-major [8, 4096] layout; the sampler state is row-major.
        let ss_noise_flat = philox_normals(&device, self.seed, TRELLIS_NOISE_STREAMS[0], 8 * 4096)?;
        let mut ss_noise = vec![0f32; ss_noise_flat.len()];
        for (index, value) in ss_noise_flat.iter().enumerate() {
            ss_noise[(index % 4096) * 8 + index / 4096] = *value;
        }
        let hr_coordinates = {
            let mut flow = TrellisSsFlow::load(
                &device,
                &mut blas,
                &checkpoint("sparse_structure_flow_model")?,
                ss_tokens,
                limit,
            )?;
            let (z_s, _) = flow.sample(
                &blas,
                &ss_noise,
                &cond_512,
                StageSampling {
                    sparse: false,
                    guided: true,
                    concat: None,
                },
                false,
            )?;
            drop(flow);
            let mut latent = vec![0f32; z_s.len()];
            for (index, value) in z_s.iter().enumerate() {
                latent[(index % 8) * 4096 + index / 8] = *value;
            }
            // pipeline.json names the structure decoder inside the
            // TRELLIS-image-large package that ships beside this model.
            let structure_root = self.model.join("../TRELLIS-image-large");
            let logits = {
                let decoder = super::pixal3d::PixalDecoder::open(
                    &device,
                    &structure_root,
                    crate::models::pixal3d::DecoderKind::Structure,
                    self.runtime,
                    limit,
                )?;
                decoder.structure(&latent)?
            };
            let sites = super::pixal3d::PixalDecoder::structure_sites(&logits, 64, 32)?;
            let lr_sites: Vec<[i32; 3]> = sites
                .coordinates()
                .iter()
                .map(|c| [c[1], c[2], c[3]])
                .collect();
            let lr_noise = philox_normals(
                &device,
                self.seed,
                TRELLIS_NOISE_STREAMS[1],
                lr_sites.len() * 32,
            )?;
            let lr_slat = {
                let mut flow = TrellisSsFlow::load_flow(
                    &device,
                    &mut blas,
                    &checkpoint("shape_slat_flow_model_512")?,
                    &lr_sites,
                    ss_tokens,
                    limit,
                    true,
                )?;
                let (state, _) = flow.sample(
                    &blas,
                    &lr_noise,
                    &cond_512,
                    StageSampling {
                        sparse: true,
                        guided: true,
                        concat: None,
                    },
                    false,
                )?;
                drop(flow);
                normalize_slat(&state, &shape_mean, &shape_std)
            };
            {
                let decoder = super::pixal3d::PixalDecoder::open(
                    &device,
                    self.model,
                    crate::models::pixal3d::DecoderKind::Shape,
                    self.runtime,
                    limit,
                )?;
                let coords4: Vec<[i32; 4]> =
                    lr_sites.iter().map(|c| [0, c[0], c[1], c[2]]).collect();
                let (decoded, _) = decoder.decode(coords4, &lr_slat, &[])?;
                decoded.coordinates
            }
        };
        // Published cascade rule: truncating quantize-unique with the -128
        // reduction while the token count stays >= 49152 (floor 1024).
        let quantize = |resolution: usize| -> Vec<[i32; 4]> {
            let mut quantized: Vec<[i32; 4]> = hr_coordinates
                .iter()
                .map(|c| {
                    [
                        c[0],
                        (((c[1] as f64 + 0.5) / 512.0 * (resolution as f64 / 16.0)) as i32),
                        (((c[2] as f64 + 0.5) / 512.0 * (resolution as f64 / 16.0)) as i32),
                        (((c[3] as f64 + 0.5) / 512.0 * (resolution as f64 / 16.0)) as i32),
                    ]
                })
                .collect();
            quantized.sort_unstable();
            quantized.dedup();
            quantized
        };
        let mut hr_resolution = 1024usize;
        let mut hr_sites4 = quantize(hr_resolution);
        while hr_sites4.len() >= 49152 && hr_resolution > 1024 {
            hr_resolution -= 128;
            hr_sites4 = quantize(hr_resolution);
        }
        let hr_sites: Vec<[i32; 3]> = hr_sites4.iter().map(|c| [c[1], c[2], c[3]]).collect();
        let hr_noise = philox_normals(
            &device,
            self.seed,
            TRELLIS_NOISE_STREAMS[2],
            hr_sites.len() * 32,
        )?;
        let shape_slat = {
            let mut flow = TrellisSsFlow::load_flow(
                &device,
                &mut blas,
                &checkpoint("shape_slat_flow_model_1024")?,
                &hr_sites,
                hr_tokens,
                limit,
                true,
            )?;
            let (state, _) = flow.sample(
                &blas,
                &hr_noise,
                &cond_1024,
                StageSampling {
                    sparse: true,
                    guided: true,
                    concat: None,
                },
                false,
            )?;
            drop(flow);
            normalize_slat(&state, &shape_mean, &shape_std)
        };
        let (mesh, guides) = {
            let decoder = super::pixal3d::PixalDecoder::open(
                &device,
                self.model,
                crate::models::pixal3d::DecoderKind::Shape,
                self.runtime,
                limit,
            )?;
            let latent = device.stream.clone_htod(&shape_slat)?;
            let (mesh, guides) = decoder.shape_mesh_device(
                hr_sites4.clone(),
                latent,
                u32::try_from(hr_resolution)?,
            )?;
            (mesh, guides)
        };
        ensure!(!guides.is_empty(), "shape decode produced no guides");
        let tex_noise = philox_normals(
            &device,
            self.seed,
            TRELLIS_NOISE_STREAMS[3],
            hr_sites.len() * 32,
        )?;
        let concat: Vec<bf16> = shape_slat
            .chunks(32)
            .flat_map(|row| {
                (0..32).map(|channel| {
                    bf16::from_f32((row[channel] - shape_mean[channel]) / shape_std[channel])
                })
            })
            .collect();
        let tex_slat = {
            let mut flow = TrellisSsFlow::load_flow(
                &device,
                &mut blas,
                &checkpoint("tex_slat_flow_model_1024")?,
                &hr_sites,
                hr_tokens,
                limit,
                false,
            )?;
            let (state, _) = flow.sample(
                &blas,
                &tex_noise,
                &cond_1024,
                StageSampling {
                    sparse: true,
                    guided: false,
                    concat: Some(&concat),
                },
                false,
            )?;
            drop(flow);
            normalize_slat(&state, &tex_mean, &tex_std)
        };
        let material = {
            let decoder = super::pixal3d::PixalDecoder::open(
                &device,
                self.model,
                crate::models::pixal3d::DecoderKind::Texture,
                self.runtime,
                limit,
            )?;
            let latent = device.stream.clone_htod(&tex_slat)?;
            let (decoded, generated) = decoder.decode_device(hr_sites4, latent, &guides)?;
            ensure!(
                generated.is_empty(),
                "texture decoder predicted subdivision"
            );
            decoded.features
        };
        Ok(TrellisMesh {
            vertices: mesh.vertices,
            faces: mesh.faces,
            material,
            resolution: u32::try_from(hr_resolution)?,
        })
    }
}

fn ensure_captured_blocks(blocks: &[usize], total: usize, slots: usize) -> Result<()> {
    ensure!(
        blocks.len() <= slots,
        "capture has {slots} slots; {blocks:?} requested"
    );
    for pair in blocks.windows(2) {
        ensure!(
            pair[0] < pair[1],
            "captured blocks must be strictly ascending: {blocks:?}"
        );
    }
    if let Some(&last) = blocks.last() {
        ensure!(last < total, "captured block {last} beyond {total} blocks");
    }
    Ok(())
}

#[cfg(test)]
mod tests;
