mod decode;
mod layers;
pub(crate) mod syn;
mod syn_weights;

use crate::backend::gpu::CudaFunction;
use crate::backend::gpu::CudaGraph;
use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::Device;
use crate::backend::gpu::DevicePtr;
#[cfg(test)]
use crate::backend::gpu::LaunchConfig;
use crate::backend::gpu::PinnedHostSlice;
use crate::backend::gpu::PushKernelArg;
#[cfg(feature = "cuda")]
use crate::backend::gpu::calibrate::closure::Closure;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::view;
use crate::backend::gpu::copy::pinned_zeros;
use crate::backend::gpu::cubin;
use crate::backend::gpu::ops::attention::flash::Flash;
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::common::Ops;
use crate::backend::gpu::weights::WeightCatalog;
use crate::backend::gpu::weights::checkpoint_mapped;
use crate::models::music3::ArCheckpoint;
use anyhow::{Result, ensure};
use half::bf16;
#[cfg(feature = "cuda")]
use std::rc::Rc;
use std::{collections::BTreeMap, path::Path};
pub(crate) use syn_weights::MUSIC3_NORMAL_STREAM;
pub use syn_weights::Music3SynWeights;
#[cfg(test)]
use syn_weights::synthesis_bytes;
use syn_weights::{syn_resident_bytes, synthesis_fits};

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

#[cfg(test)]
mod tests;
