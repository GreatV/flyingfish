//! MAGI-2-preview transformer layer (the publisher's `TransformerLayer`, dense or `moe_layers`,
//! inference/model/magi2_preview.py at f68a0f9b) on CUDA, BF16 with F32 norms, mHC mixes, RoPE
//! tables, sink logits and router logits.
use super::Device;
use super::blas::Blas;
use super::contracts::{Tensor, TensorMut, view};
use super::copy::{htod_async, pinned_zeros};
use super::flash::{Flash, Query, RowWindow, RowWindows, Shape};
use super::mhc::{HcCombOrientation, HcParams, HcRounding, HcUpdate, MhcOps};
use crate::backend::gpu::{
    CudaEvent, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, DevicePtrMut,
    DeviceRepr, LaunchConfig, PinnedHostSlice, PushKernelArg,
};
use crate::checkpoint::{MappedCheckpoint, TensorManifest};
use crate::experts::disk::{AlignedBytes, SpanReader};
use crate::magi2::{MODALITIES, Magi2Moe, Magi2Spec};
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::{collections::HashMap, path::Path, rc::Rc, sync::Arc};

#[path = "engine_magi2_refiner.rs"]
mod refiner;
pub use refiner::{Refiner, RefinerLayer, RefinerSpec, Window, WindowPlan};

#[cfg(test)]
#[path = "engine_magi2_tests.rs"]
mod tests;

/// `MultiModalityRMSNorm` epsilon of every norm in the layer.
const NORM_EPS: f32 = 1e-6;
/// `MHCHandler` sinkhorn rounds and epsilon.
const SINKHORN_ITERS: u32 = 20;
const SINKHORN_EPS: f32 = 1e-12;
/// swiglu7: `alpha`, clamp limit and the linear-branch offset.
const SWIGLU_ALPHA: f32 = 1.702;
const SWIGLU_LIMIT: f32 = 7.0;
const SWIGLU_OFFSET: f32 = 1.0;
/// Assignments per `moe_head_expert_ffn_t64` block; the expert head width the kernel computes.
const EXPERT_TILE: usize = 64;
const EXPERT_WIDTH: usize = 256;

/// Intermediate columns `moe_head_expert_ffn_t64` stages per chunk.
const EXPERT_CHUNK: usize = 128;

/// Dynamic shared bytes of `moe_head_expert_ffn_t64`: the `[64, 256]` input and `[64, 128]` hidden
/// 16-bit tiles and two `[16, 16]` F32 stages for each of 8 warps (65,536 B).
fn expert_shared_bytes() -> usize {
    (EXPERT_TILE * EXPERT_WIDTH + EXPERT_TILE * EXPERT_CHUNK) * 2 + 8 * 2 * 256 * 4
}

/// The dimensions `Work::shared` sizes its buffers from.
#[derive(Clone, Copy)]
struct WorkShape {
    hidden: usize,
    streams: usize,
    heads: usize,
    head_dim: usize,
    dense_ffn: usize,
    ffn: usize,
    route_heads: usize,
    top_k: usize,
    experts: usize,
}

impl WorkShape {
    fn of(spec: &Magi2Spec) -> Self {
        Self {
            hidden: spec.hidden,
            streams: spec.streams,
            heads: spec.heads,
            head_dim: spec.head_dim,
            dense_ffn: spec.dense_ffn,
            ffn: spec.moe.shared_ffn,
            route_heads: spec.moe.heads,
            top_k: spec.moe.top_k,
            experts: spec.moe.experts,
        }
    }
}

/// Device bytes a forward of `rows` tokens holds while its layers run: the shared work set, the
/// BF16 state pair, the RoPE table and the time embedding, each allocation rounded up to the 2
/// MiB allocation page.
fn forward_bytes(spec: &Magi2Spec, time_channels: usize, rows: usize) -> usize {
    let page = 2 << 20;
    let wide = spec.streams * spec.hidden;
    let rotary = 3 * (spec.head_dim / 8) * 2;
    let round = |bytes: usize| bytes.div_ceil(page) * page;
    Work::shared_bytes(rows, WorkShape::of(spec), page)
        + 2 * round(rows * wide * 2)
        + round(rows * rotary * 4)
        + round(rows * time_channels * 4)
}

/// Device bytes `Layer::upload_weights` allocates for layer `layer` (each `CudaSlice` rounded up
/// to `page`).
fn streamed_layer_bytes(spec: &Magi2Spec, layer: usize, page: usize) -> usize {
    let round = |bytes: usize| bytes.div_ceil(page) * page;
    let m = spec.modalities(layer);
    let h = spec.hidden;
    let q = spec.heads * spec.head_dim;
    let qkv = q + 2 * spec.kv_heads * spec.head_dim;
    let wide = spec.streams * h;
    let mix = 2 * spec.streams + spec.streams * spec.streams;
    let is_moe = spec.moe.layers.contains(&layer);
    let common: usize = [
        m * h * 4,
        m * spec.heads * h * 2,
        m * qkv * h * 2,
        m * h * q * 2,
        m * spec.head_dim * 4,
        m * spec.head_dim * 4,
        spec.sink_tokens * spec.heads * 4,
        (if is_moe { MODALITIES } else { m }) * h * 4,
    ]
    .into_iter()
    .map(round)
    .sum();
    let sites = 2 * (m * round(mix * wide * 4) + round(mix * 4) + round(3 * 4));
    let mlp: usize = if is_moe {
        let moe = &spec.moe;
        let routed = moe.heads * moe.experts;
        let d_head = h / moe.heads;
        [
            h * h * 2,
            h * h * 2,
            2 * moe.shared_ffn * h * 2,
            h * moe.shared_ffn * 2,
            MODALITIES * 2 * moe.modality_ffn * h * 2,
            MODALITIES * h * moe.modality_ffn * 2,
            routed * d_head * 4,
            routed * 4,
        ]
        .into_iter()
        .map(round)
        .sum()
    } else {
        round(m * 2 * spec.dense_ffn * h * 2) + round(m * h * spec.dense_ffn * 2)
    };
    common + sites + mlp
}

/// Peak device bytes of simultaneously live streamed layer weights over the layer order: the
/// largest adjacent current+next pair where each layer in `streamed` is streamed from host.
fn streamed_pair_bytes(spec: &Magi2Spec, streamed: &[bool]) -> usize {
    let page = 2 << 20;
    let bytes = |i: usize| {
        if streamed[i] {
            streamed_layer_bytes(spec, i, page)
        } else {
            0
        }
    };
    match streamed.len() {
        0 => 0,
        1 => bytes(0),
        n => (0..n - 1)
            .map(|i| bytes(i) + bytes(i + 1))
            .max()
            .unwrap_or(0),
    }
}

/// Counted device bytes reserved beside the expert pool for a forward of `rows` tokens:
/// `forward_bytes`, the peak current+next streamed layer weight pair, Flash LSE, the step's
/// MoE tile descriptor uploads and 3-plane pool rounding, bounded below by the pre/post-adapter
/// peaks.
fn forward_reservation_bytes(
    spec: &Magi2Spec,
    time_channels: usize,
    rows: usize,
    streamed_pair: usize,
) -> usize {
    let page = 2 << 20;
    let round = |bytes: usize| bytes.div_ceil(page) * page;
    let wide = spec.streams * spec.hidden;
    let rotary = 3 * (spec.head_dim / 8) * 2;
    let flash_lse = round(rows * spec.heads * 4);
    let slots = spec.moe.heads * spec.moe.experts;
    let routes = rows * spec.moe.heads * spec.moe.top_k;
    let max_tiles = slots + routes / EXPERT_TILE;
    let step_temps = 4 * round(max_tiles * 4) + 3 * page;
    let layer_peak =
        forward_bytes(spec, time_channels, rows) + streamed_pair + flash_lse + step_temps;
    let max_in = spec.video_in.max(spec.audio_in).max(spec.text_in);
    let pre_peak = 2 * round(rows * wide * 2)
        + round(rows * rotary * 4)
        + round(rows * time_channels * 4)
        + round(rows * wide * 4)
        + round(rows * max_in * 4)
        + 3 * page;
    let post_peak = round(rows * wide * 2)
        + round(rows * wide * 4)
        + round(rows * spec.video_in.max(spec.audio_in) * 4)
        + 3 * page;
    layer_peak.max(pre_peak).max(post_peak)
}

/// Device bytes of layer `layer`'s non-expert weights as `Layer::host_tables` holds them:
/// every tensor under the layer but the routed experts and `mhc_norm.weight` (folded into the
/// `fn`s), each `mhc_phi_fused_*` once per weight set.
fn layer_weight_bytes(spec: &Magi2Spec, manifest: &TensorManifest, layer: usize) -> usize {
    let prefix = format!("block.layers.{layer}.");
    let sets = spec.modalities(layer);
    manifest
        .entries
        .iter()
        .filter_map(|(name, entry)| name.strip_prefix(&prefix).map(|role| (role, entry.bytes)))
        .map(|(role, bytes)| {
            if role.starts_with("mlp.moe_mlp.W_") || role == "mhc_norm.weight" {
                0
            } else if role.starts_with("mhc_phi_fused_") {
                sets * bytes
            } else {
                bytes
            }
        })
        .sum()
}

/// Where the non-expert weights live between forwards, counted from the manifest: on the device
/// when free device memory holds them beside a one-branch forward of the publisher's default
/// request (10 s at 512 x 896 with the longest text) and two expert entries; else in pinned host
/// memory when they take at most half of the available host memory; else read from the checkpoint
/// each forward.
fn weight_placement(
    rt: &Runtime,
    (spec, manifest): (&Magi2Spec, &TensorManifest),
    (sampler, time_channels): (&crate::magi2::SamplerConfig, usize),
) -> Result<Placement> {
    let weights: usize = (0..spec.layers)
        .map(|layer| layer_weight_bytes(spec, manifest, layer))
        .sum();
    let (frames, audio_rows) = sampler.lengths(10.0)?;
    let [_, sh, sw] = sampler.vae_stride;
    let rows = frames * (512 / sh) * (896 / sw) + audio_rows + crate::magi2::MAX_TEXT_TOKENS + 1;
    let moe = spec
        .moe
        .layers
        .first()
        .context("MAGI-2 preview has no MoE layer")?;
    let slot: usize = ["W_gate", "W_up", "W_down"]
        .iter()
        .map(|name| {
            let key = format!("block.layers.{moe}.mlp.moe_mlp.{name}");
            let entry = manifest
                .entries
                .get(&key)
                .with_context(|| format!("{key} missing"))?;
            let slots = *entry.shape.first().context("expert tensor rank 0")?;
            Ok(entry.bytes / slots)
        })
        .sum::<Result<usize>>()?;
    let (free, _) = rt.device.ctx.mem_get_info()?;
    let host = usize::try_from(crate::backend::setup::host_memory(Path::new("/"))?)?;
    Ok(
        if free >= weights + forward_reservation_bytes(spec, time_channels, rows, 0) + 2 * slot {
            Placement::Device
        } else if weights <= host / 2 {
            Placement::Pinned
        } else {
            Placement::Mapped
        },
    )
}

/// The `weight_placement` choice.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Placement {
    Device,
    Pinned,
    Mapped,
}

/// Where one layer's non-expert weights live between forwards.
enum Home {
    Device(Box<Weights>),
    /// `Layer::host_tables` in one pinned allocation, with `(name, offset, bytes)` of each.
    Pinned(PinnedHostSlice<u8>, Vec<(String, usize, usize)>),
    Mapped,
}

/// The table named `name` of `tables`.
fn table_named<'a>(tables: &'a [(String, Vec<u8>)], name: &str) -> Result<&'a [u8]> {
    tables
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, t)| t.as_slice())
        .with_context(|| format!("no host table {name}"))
}

/// Whether the guidance branches run one a forward: `false` when `free` device bytes leave two
/// expert entries of `slot` bytes beside a packed forward of `whole` bytes, `true` when they do
/// beside a one-branch forward of `half` bytes; an error naming every figure otherwise.
fn branch_split(free: usize, (whole, half): (usize, usize), slot: usize) -> Result<bool> {
    if free.saturating_sub(whole) >= 2 * slot {
        Ok(false)
    } else if free.saturating_sub(half) >= 2 * slot {
        Ok(true)
    } else {
        anyhow::bail!(
            "{free} free device bytes hold no two expert entries of {slot} beside a forward of {whole} or {half} bytes"
        )
    }
}

/// Expert passes a MoE layer's routed contributions are spread over: the contribution buffer
/// holds `ceil(routes / CONTRIB_PASSES)` assignments.
const CONTRIB_PASSES: usize = 8;
/// Rows of one dense-MLP pass: the smallest M at which an M x 12,288 x 3,072 GEMM still spans at
/// least 64 row tiles of 128 on sm_75 through sm_120.
const MLP_ROWS: usize = 8192;
/// Merged direct expert reads are capped at this many bytes.
const READ_SPAN_BYTES: u64 = 16 << 20;

/// Entry of each assigned slot, and the `(slot, entry)` pairs whose bytes must be read.
type Assignment = (Vec<usize>, Vec<(usize, usize)>);
/// `(first row, rows, modality)` runs and the `(first row, rows)` attention sequences of a step.
pub(crate) type RowRuns<'a> = (&'a [(usize, usize, usize)], &'a [(usize, usize)]);
/// `(first row, rows, weight set)` runs of the shared and of the modality weights.
type SetRuns<'a> = (&'a [(usize, usize, usize)], &'a [(usize, usize, usize)]);
/// A 16-bit device buffer and an element offset into it.
type Offset<'a> = (&'a CudaSlice<bf16>, usize);

/// One mHC site (before attention or before the MLP): F32 fn `[24, streams*hidden]` per weight
/// set with `diag(mhc_norm + 1)` folded in, base `[pre 4 | post 4 | res 16]` and scale
/// `alpha * 1/sqrt(streams*hidden)` for pre, post and res.
struct MhcSite {
    fns: Vec<CudaSlice<f32>>,
    base: CudaSlice<f32>,
    scale: CudaSlice<f32>,
}

struct Kernels {
    norm: CudaFunction,
    rotary_q: CudaFunction,
    rotary_kv: CudaFunction,
    swiglu: CudaFunction,
    gate: CudaFunction,
    add: CudaFunction,
    adapter: CudaFunction,
    norm_f32x: CudaFunction,
    residual: CudaFunction,
    route: CudaFunction,
    slot_counts: CudaFunction,
    slot_scatter: CudaFunction,
    group_order: CudaFunction,
    experts: CudaFunction,
    combine_range: CudaFunction,
    mixes: CudaFunction,
}

/// Weights of one layer; per-modality tensors keep the published `[sets * out, in]` layout.
struct Weights {
    attention_norm: CudaSlice<f32>,
    linear_g: CudaSlice<bf16>,
    linear_qkv: CudaSlice<bf16>,
    linear_proj: CudaSlice<bf16>,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    sinks: CudaSlice<f32>,
    mlp_norm: CudaSlice<f32>,
    mlp: Mlp,
    sites: [MhcSite; 2],
}

/// The MLP of a layer: swiglu7 `up_gate`/`down`, or the multi-head MoE with shared experts.
enum Mlp {
    Dense {
        up_gate: CudaSlice<bf16>,
        down: CudaSlice<bf16>,
    },
    Moe(Box<MoeWeights>),
}

/// `MultiHeadMoELayer` weights. Router `gate` `[heads * experts, 256]` F32, `bias` the
/// `expert_bias_ema` values; the routed experts stay in their shards (`Layer::experts`).
struct MoeWeights {
    split: CudaSlice<bf16>,
    merge: CudaSlice<bf16>,
    shared_fc1: CudaSlice<bf16>,
    shared_fc2: CudaSlice<bf16>,
    modality_fc1: CudaSlice<bf16>,
    modality_fc2: CudaSlice<bf16>,
    gate: CudaSlice<f32>,
    bias: CudaSlice<f32>,
}

/// One MoE layer's `W_gate`, `W_up` and `W_down` in their shards: a direct reader, the tensor's
/// first byte and the bytes of one slot, per tensor.
struct ExpertFiles {
    readers: Vec<SpanReader>,
    starts: [u64; 3],
    bytes: [u64; 3],
}

impl ExpertFiles {
    fn open(preview: &Path, manifest: &TensorManifest, prefix: &str) -> Result<Self> {
        let mut readers = Vec::with_capacity(3);
        let (mut starts, mut bytes) = ([0u64; 3], [0u64; 3]);
        for (i, name) in ["W_gate", "W_up", "W_down"].iter().enumerate() {
            let key = format!("{prefix}.mlp.moe_mlp.{name}");
            let entry = manifest
                .entries
                .get(&key)
                .with_context(|| format!("{key} missing from the manifest"))?;
            let slots = *entry.shape.first().context("expert tensor rank 0")?;
            ensure!(
                slots > 0 && entry.bytes.is_multiple_of(slots),
                "{key}: {} bytes over {slots} slots",
                entry.bytes
            );
            readers.push(SpanReader::open(&preview.join(&entry.shard), true)?);
            starts[i] = entry.data_start + entry.data_offsets[0];
            bytes[i] = (entry.bytes / slots) as u64;
        }
        Ok(Self {
            readers,
            starts,
            bytes,
        })
    }
}

/// The `(layer, slot)` each of `tags.len()` pool entries holds. The first `fixed` distinct slots
/// assigned keep their entries until `clear`; every other slot takes the next entry of
/// `fixed..capacity` in cursor order that no slot of the same pass holds.
struct Entries {
    tags: Vec<Option<(usize, usize)>>,
    held: HashMap<(usize, usize), usize>,
    fixed: usize,
    homes: usize,
    cursor: usize,
}

impl Entries {
    /// `capacity` entries of which the first `fixed` (less than `capacity`) are fixed homes.
    fn new(capacity: usize, fixed: usize) -> Result<Self> {
        ensure!(
            fixed < capacity,
            "{fixed} fixed expert entries leave no rotating entry of {capacity}"
        );
        Ok(Self {
            tags: vec![None; capacity],
            held: HashMap::new(),
            fixed,
            homes: 0,
            cursor: fixed,
        })
    }

    /// Entries outside the fixed homes; a pass assigns at most this many misses.
    fn rotating(&self) -> usize {
        self.tags.len() - self.fixed
    }

    /// Entry of each of `slots` (ascending, at most the capacity) of `layer`, and the
    /// `(slot, entry)` pairs whose bytes must be read.
    fn assign(&mut self, layer: usize, slots: &[usize]) -> Result<Assignment> {
        self.assign_avoiding(layer, slots, &[])
    }

    /// `assign` that also leaves the entries in `avoid` untouched.
    fn assign_avoiding(
        &mut self,
        layer: usize,
        slots: &[usize],
        avoid: &[usize],
    ) -> Result<Assignment> {
        let capacity = self.tags.len();
        ensure!(
            slots.len() + avoid.len() <= capacity && slots.windows(2).all(|w| w[0] < w[1]),
            "{} expert slots beside {} kept entries are not ascending within {capacity}",
            slots.len(),
            avoid.len()
        );
        let mut pinned = vec![false; capacity];
        for &e in avoid {
            ensure!(e < capacity, "kept entry {e} outside {capacity}");
            pinned[e] = true;
        }
        let mut entry = vec![usize::MAX; slots.len()];
        for (i, &slot) in slots.iter().enumerate() {
            if let Some(&e) = self.held.get(&(layer, slot)) {
                entry[i] = e;
                pinned[e] = true;
            }
        }
        let mut misses = Vec::new();
        for (i, &slot) in slots.iter().enumerate() {
            if entry[i] != usize::MAX {
                continue;
            }
            let e = if self.homes < self.fixed {
                self.homes += 1;
                self.homes - 1
            } else {
                let mut probes = 0;
                while pinned[self.cursor] {
                    self.cursor = if self.cursor + 1 == capacity {
                        self.fixed
                    } else {
                        self.cursor + 1
                    };
                    probes += 1;
                    ensure!(
                        probes <= self.rotating(),
                        "no rotating expert entry is free in this pass"
                    );
                }
                let e = self.cursor;
                self.cursor = if e + 1 == capacity { self.fixed } else { e + 1 };
                e
            };
            pinned[e] = true;
            if let Some(old) = self.tags[e].take() {
                self.held.remove(&old);
            }
            self.tags[e] = Some((layer, slot));
            self.held.insert((layer, slot), e);
            entry[i] = e;
            misses.push((slot, e));
        }
        Ok((entry, misses))
    }

    /// Forgets every holding, the fixed homes included.
    fn clear(&mut self) {
        self.tags.fill(None);
        self.held.clear();
        self.homes = 0;
        self.cursor = self.fixed;
    }
}

/// One pass made ready on the host: the device entry of each slot and the `(host slot, entry)`
/// copies of its device misses.
struct Prepared {
    layer: usize,
    entries: Vec<usize>,
    copies: Vec<(usize, usize)>,
}

/// `[first, end)` ranges of `union` (ascending slots) in order: each holds at most `pass_slots`
/// slots and at most `budget` assignments (`offset[slot + 1] - offset[slot]` per slot). A slot of
/// more than `budget` assignments is an error.
fn assignment_passes(
    union: &[usize],
    offset: &[usize],
    pass_slots: usize,
    budget: usize,
) -> Result<Vec<(usize, usize)>> {
    ensure!(pass_slots > 0, "expert passes of no slot");
    let (mut passes, mut first, mut assigned) = (Vec::new(), 0usize, 0usize);
    for (i, &slot) in union.iter().enumerate() {
        let n = offset[slot + 1] - offset[slot];
        ensure!(
            n <= budget,
            "expert slot {slot} holds {n} assignments beyond a pass budget of {budget}"
        );
        if i > first && (i - first == pass_slots || assigned + n > budget) {
            passes.push((first, i));
            (first, assigned) = (i, 0);
        }
        assigned += n;
    }
    if first < union.len() {
        passes.push((first, union.len()));
    }
    Ok(passes)
}

/// `[c0, c1)` passes of at most `MLP_ROWS` rows over `rows`.
fn passes(rows: usize) -> Vec<(usize, usize)> {
    (0..rows)
        .step_by(MLP_ROWS)
        .map(|c0| (c0, (c0 + MLP_ROWS).min(rows)))
        .collect()
}

/// `(first row, end row, set)` of each of `ranges` within the pass `[c0, c1)`.
fn chunk_parts(
    ranges: &[(usize, usize, usize)],
    (c0, c1): (usize, usize),
) -> Vec<(usize, usize, usize)> {
    ranges
        .iter()
        .map(|&(start, len, set)| (start.max(c0), (start + len).min(c1), set))
        .filter(|&(a, b, _)| a < b)
        .collect()
}

/// `(first host slot, first entry, length)` of each maximal run of `pairs` whose host slots and
/// entries both step by one.
fn contiguous_runs(pairs: &[(usize, usize)]) -> Vec<(usize, usize, usize)> {
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    for &(h, e) in pairs {
        match runs.last_mut() {
            Some((h0, e0, n)) if h == *h0 + *n && e == *e0 + *n => *n += 1,
            _ => runs.push((h, e, 1)),
        }
    }
    runs
}

/// Byte offset of host slot `h` of tensor `t` (gate, up, down) in a host cache of `capacity` slots
/// laid out as one plane per tensor, `[t][slot][bytes[t]]`.
fn plane_at(bytes: &[usize; 3], capacity: usize, t: usize, h: usize) -> usize {
    capacity * bytes[..t].iter().sum::<usize>() + h * bytes[t]
}

/// Slots in both ascending lists.
fn overlap(previous: &[usize], current: &[usize]) -> usize {
    let (mut i, mut j, mut n) = (0, 0, 0);
    while i < previous.len() && j < current.len() {
        match previous[i].cmp(&current[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                n += 1;
                i += 1;
                j += 1;
            }
        }
    }
    n
}

/// Per-layer expert supply counts since the pool was created: routed-slot unions (summed over
/// steps), their overlap with the layer's previous union, and where each union slot came from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayerCounters {
    pub steps: u64,
    pub union: u64,
    pub overlap: u64,
    pub device_hits: u64,
    pub host_hits: u64,
    pub disk_reads: u64,
    pub prefetched: u64,
}

/// Device expert entries shared by every MoE layer, over a pinned host cache of slots. Entry `i`
/// of each of `entries` (gate, up, down) holds the slot `tags` names; a layer step copies the
/// routed slots the device does not hold from the host cache, reading from the shards only the
/// slots the host cache does not hold, at most `pass_slots` per pass, the next pass's reads running
/// while the current pass computes. `prefetch` copies a layer's
/// previous union from the host cache on `copy` while the current layer computes.
pub struct ExpertPool {
    /// Entries hold FP16 (the runtime's 16-bit storage below sm80).
    half: bool,
    entries: [CudaSlice<u8>; 3],
    bytes: [usize; 3],
    capacity: usize,
    tags: Entries,
    host: PinnedHostSlice<u8>,
    host_tags: Entries,
    copy: Arc<CudaStream>,
    prefetched: Option<CudaEvent>,
    /// Recorded after the copies of the last commit.
    copied: Option<CudaEvent>,
    scratch: Option<AlignedBytes>,
    moe_layers: Vec<usize>,
    unions: HashMap<usize, Vec<usize>>,
    counters: std::collections::BTreeMap<usize, LayerCounters>,
    loaded: u64,
}

impl ExpertPool {
    /// `capacity` device entries and `host_capacity` pinned host slots on the device of `layer`.
    pub fn new(layer: &Layer, capacity: usize, host_capacity: usize) -> Result<Self> {
        let files = layer
            .experts
            .as_ref()
            .context("an expert pool is sized from a MoE layer")?;
        let slots = layer.moe.heads * layer.moe.experts * layer.moe.layers.len();
        ensure!(
            (1..=slots).contains(&capacity) && (1..=slots).contains(&host_capacity),
            "expert pool capacity {capacity}, host {host_capacity} outside 1..={slots}"
        );
        let bytes = files.bytes.map(|b| b as usize);
        let s = &layer.rt.device.stream;
        let slot_bytes: usize = bytes.iter().sum();
        let per_layer = layer.moe.heads * layer.moe.experts;
        let fixed = |entries: usize| entries - per_layer.min(entries.div_ceil(2));
        Ok(Self {
            half: layer.rt.half,
            entries: [
                s.alloc_zeros(capacity * bytes[0])?,
                s.alloc_zeros(capacity * bytes[1])?,
                s.alloc_zeros(capacity * bytes[2])?,
            ],
            bytes,
            capacity,
            tags: Entries::new(capacity, fixed(capacity))?,
            host: pinned_zeros(&layer.rt.device.ctx, host_capacity * slot_bytes)?,
            host_tags: Entries::new(host_capacity, fixed(host_capacity))?,
            copy: layer.rt.device.ctx.new_stream()?,
            prefetched: None,
            copied: None,
            scratch: None,
            moe_layers: layer.moe.layers.clone(),
            unions: HashMap::new(),
            counters: std::collections::BTreeMap::new(),
            loaded: 0,
        })
    }

    /// The largest pool that leaves free on the device of `layer` twice the counted `Work` bytes
    /// for `rows` tokens plus the step's state, Flash LSE, cuBLAS workspace and pool-entry page
    /// rounding, at most every slot of every MoE layer; the host cache takes half the host memory
    /// available to this process.
    pub fn fit(layer: &Layer, rows: usize) -> Result<Self> {
        let (free, _) = layer.rt.device.ctx.mem_get_info()?;
        let page = 2 << 20;
        let round = |bytes: usize| bytes.div_ceil(page) * page;
        let shape = WorkShape {
            hidden: layer.hidden,
            streams: layer.streams,
            heads: layer.heads,
            head_dim: layer.head_dim,
            dense_ffn: layer.ffn,
            ffn: layer.ffn,
            route_heads: layer.moe.heads,
            top_k: layer.moe.top_k,
            experts: layer.moe.experts,
        };
        let work_bytes = Work::shared_bytes(rows, shape, page);
        let wide = layer.streams * layer.hidden;
        let state_bytes = 2 * round(rows * wide * 2) + round(rows * layer.rotary * 4);
        let flash_bytes = round(rows * layer.heads * 4);
        let blas_bytes = round(layer.rt.blas.workspace_bytes());
        let keep = 2 * work_bytes + state_bytes + flash_bytes + blas_bytes + 3 * page;
        Self::beside(layer, free, keep)
    }

    /// The largest pool within `free` device bytes that leaves `keep` of them, and the host cache
    /// in half of `setup::host_memory`, each at most every slot of every MoE layer.
    fn beside(layer: &Layer, free: usize, keep: usize) -> Result<Self> {
        let files = layer
            .experts
            .as_ref()
            .context("an expert pool is sized from a MoE layer")?;
        let slot_bytes: usize = files.bytes.iter().map(|&b| b as usize).sum();
        let capacity = free.saturating_sub(keep) / slot_bytes;
        let host =
            usize::try_from(crate::backend::setup::host_memory(Path::new("/"))?)? / 2 / slot_bytes;
        let slots = layer.moe.heads * layer.moe.experts * layer.moe.layers.len();
        ensure!(
            capacity > 0 && host > 0,
            "{free} free device bytes beside {keep} and the host budget hold no expert slot of {slot_bytes}"
        );
        Self::new(layer, capacity.min(slots), host.min(slots))
    }

    /// Entries this pool holds.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Expert slots read from the shards since the pool was created.
    pub fn loaded(&self) -> u64 {
        self.loaded
    }

    /// Supply counts per MoE layer.
    pub fn counters(&self) -> &std::collections::BTreeMap<usize, LayerCounters> {
        &self.counters
    }

    /// Records `union` (ascending) as `layer`'s routed slots of this step.
    fn begin_layer(&mut self, layer: usize, union: &[usize]) {
        let previous = self
            .unions
            .insert(layer, union.to_vec())
            .unwrap_or_default();
        let c = self.counters.entry(layer).or_default();
        c.steps += 1;
        c.union += union.len() as u64;
        c.overlap += overlap(&previous, union) as u64;
    }

    /// Slots one pass holds: at most the rotating entries of either tier.
    fn pass_slots(&self) -> usize {
        self.tags.rotating().min(self.host_tags.rotating())
    }

    /// Assigns the device entries of `slots` (ascending, at most `pass_slots`) of `layer` and reads
    /// the device misses the host cache lacks from the shards, after the copies of the last commit
    /// and of the last prefetch complete. A failed read forgets every holding.
    fn prepare(&mut self, files: &ExpertFiles, layer: usize, slots: &[usize]) -> Result<Prepared> {
        ensure!(
            files.bytes.map(|b| b as usize) == self.bytes,
            "expert slot bytes {:?} differ from the pool's {:?}",
            files.bytes,
            self.bytes
        );
        ensure!(
            slots.len() <= self.pass_slots(),
            "{} expert slots exceed a pass of {}",
            slots.len(),
            self.pass_slots()
        );
        let read = (|| -> Result<Prepared> {
            let (entries, misses) = self.tags.assign(layer, slots)?;
            let wanted: Vec<usize> = misses.iter().map(|&(slot, _)| slot).collect();
            let (host, reads) = self.host_tags.assign(layer, &wanted)?;
            for event in [&self.copied, &self.prefetched].into_iter().flatten() {
                event.synchronize()?;
            }
            self.read(files, &reads)?;
            let c = self.counters.entry(layer).or_default();
            c.disk_reads += reads.len() as u64;
            c.host_hits += (wanted.len() - reads.len()) as u64;
            self.loaded += reads.len() as u64;
            let copies = host
                .iter()
                .zip(&misses)
                .map(|(&h, &(_, e))| (h, e))
                .collect();
            Ok(Prepared {
                layer,
                entries,
                copies,
            })
        })();
        if read.is_err() {
            self.tags.clear();
            self.host_tags.clear();
        }
        read.with_context(|| format!("MAGI-2 layer {layer} expert read"))
    }

    /// Copies a prepared pass's device misses on `s` after the last prefetch and returns the device
    /// entry of each slot.
    fn commit(&mut self, s: &Arc<CudaStream>, prepared: Prepared) -> Result<Vec<usize>> {
        if let Some(event) = self.prefetched.take() {
            s.wait(&event)?;
        }
        self.copy_runs(s, &prepared.copies)?;
        self.copied = Some(s.record_event(None)?);
        let c = self.counters.entry(prepared.layer).or_default();
        c.device_hits += (prepared.entries.len() - prepared.copies.len()) as u64;
        Ok(prepared.entries)
    }

    /// `(host slot, device entry)` pairs to the device on `s`, one copy per tensor for each run of
    /// consecutive host slots onto consecutive entries.
    fn copy_runs(&mut self, s: &Arc<CudaStream>, pairs: &[(usize, usize)]) -> Result<()> {
        let capacity = self.host_tags.tags.len();
        let bytes = self.bytes;
        let host = self.host.as_slice()?;
        for (h, e, n) in contiguous_runs(pairs) {
            for (t, entries) in self.entries.iter_mut().enumerate() {
                let width = bytes[t];
                let at = plane_at(&bytes, capacity, t, h);
                let dst = ptr_mut(entries, s) + (e * width) as u64;
                // SAFETY: the host slots are not reassigned before the stream that copies them is
                // synchronized or waited on, and the entry span lies inside the pool allocation.
                unsafe { htod_async(dst, &host[at..at + n * width], s)? };
            }
        }
        Ok(())
    }

    /// Reads `(slot, host slot)` pairs from the shards into the host cache (FP16 below sm80).
    fn read(&mut self, files: &ExpertFiles, pairs: &[(usize, usize)]) -> Result<()> {
        if pairs.is_empty() {
            return Ok(());
        }
        let capacity = self.host_tags.tags.len();
        let bytes = self.bytes;
        let host = self.host.as_mut_slice()?;
        for (t, reader) in files.readers.iter().enumerate() {
            let width = files.bytes[t];
            let requests: Vec<(u64, u64)> = pairs
                .iter()
                .map(|&(slot, _)| (files.starts[t] + slot as u64 * width, width))
                .collect();
            let alignment = reader.alignment as usize;
            let need = READ_SPAN_BYTES as usize + width as usize + 2 * alignment;
            if !self
                .scratch
                .as_ref()
                .is_some_and(|b| b.len() >= need && b.alignment() == alignment)
            {
                self.scratch = Some(AlignedBytes::new(need, alignment)?);
            }
            let scratch = self.scratch.as_mut().context("expert read scratch")?;
            reader.read_spans(&requests, READ_SPAN_BYTES, scratch, |i, read| {
                let at = plane_at(&bytes, capacity, t, pairs[i].1);
                host[at..at + read.len()].copy_from_slice(read);
                Ok(())
            })?;
        }
        if self.half {
            for (&(slot, h), t) in pairs.iter().flat_map(|p| (0..3).map(move |t| (p, t))) {
                let at = plane_at(&bytes, capacity, t, h);
                for pair in host[at..at + bytes[t]].as_chunks_mut::<2>().0 {
                    let v = bf16::from_bits(u16::from_le_bytes([pair[0], pair[1]])).to_f32();
                    let f = half::f16::from_f32(v);
                    ensure!(
                        f.is_finite(),
                        "MAGI-2 expert slot {slot} holds {v}, outside FP16"
                    );
                    pair.copy_from_slice(&f.to_bits().to_le_bytes());
                }
            }
        }
        Ok(())
    }

    /// Copies, on the copy stream after `s`'s queued work, the host-cached slots of the next MoE
    /// layer's previous union into device entries outside `keep` (the current layer's entries);
    /// the next `commit` waits on the copies.
    fn prefetch(&mut self, s: &Arc<CudaStream>, layer: usize, keep: &[usize]) -> Result<()> {
        let Some(&next) = self.moe_layers.iter().find(|&&l| l > layer) else {
            return Ok(());
        };
        let Some(previous) = self.unions.get(&next) else {
            return Ok(());
        };
        let room = self.tags.rotating().saturating_sub(keep.len());
        let wanted: Vec<usize> = previous
            .iter()
            .copied()
            .filter(|&slot| {
                !self.tags.held.contains_key(&(next, slot))
                    && self.host_tags.held.contains_key(&(next, slot))
            })
            .take(room)
            .collect();
        if wanted.is_empty() {
            return Ok(());
        }
        let (_, misses) = self.tags.assign_avoiding(next, &wanted, keep)?;
        let copy = self.copy.clone();
        copy.wait(&s.record_event(None)?)?;
        let pairs = misses
            .iter()
            .map(|&(slot, e)| {
                let h = self.host_tags.held.get(&(next, slot));
                Ok((*h.context("prefetched slot left the host cache")?, e))
            })
            .collect::<Result<Vec<_>>>()?;
        self.copy_runs(&copy, &pairs)?;
        self.prefetched = Some(copy.record_event(None)?);
        self.counters.entry(next).or_default().prefetched += misses.len() as u64;
        Ok(())
    }
}

/// One layer resident on one device.
pub struct Layer {
    rt: Rc<Runtime>,
    home: Home,
    /// The routed experts' shards of a MoE layer.
    experts: Option<ExpertFiles>,
    /// The layer's index in the preview checkpoint.
    index: usize,
    sets: usize,
    streams: usize,
    hidden: usize,
    heads: usize,
    head_dim: usize,
    ffn: usize,
    rotary: usize,
    moe: Magi2Moe,
}

/// `range` with its modality mapped onto a weight group of `sets` sets.
fn in_sets((start, len, modality): (usize, usize, usize), sets: usize) -> (usize, usize, usize) {
    (start, len, if sets == 1 { 0 } else { modality })
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn bf16s(bytes: &[u8]) -> Vec<bf16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])))
        .collect()
}

fn ptr<T: DeviceRepr>(slice: &CudaSlice<T>, s: &Arc<CudaStream>) -> u64 {
    slice.device_ptr(s).0
}

fn ptr_mut<T: DeviceRepr>(slice: &mut CudaSlice<T>, s: &Arc<CudaStream>) -> u64 {
    slice.device_ptr_mut(s).0
}

/// The same 16-bit storage viewed as FP16 (FP16 storage below sm80).
pub(super) fn as_f16(t: Tensor<bf16, 2>) -> Result<Tensor<half::f16, 2>> {
    unsafe { Tensor::new(t.ptr, t.shape, t.stride, t.span_bytes) }
}

fn grid(elements: usize) -> Result<LaunchConfig> {
    Ok(LaunchConfig {
        grid_dim: (
            u32::try_from(elements.div_ceil(256).clamp(1, 65_535))?,
            1,
            1,
        ),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    })
}

/// Device, BLAS and kernels shared by every layer and adapter of one model.
struct Runtime {
    device: Device,
    blas: Blas,
    mhc: MhcOps,
    kernels: Kernels,
    /// 16-bit storage is FP16 (CUDA below sm80): BF16 weights and activations are held as FP16.
    half: bool,
    /// Modules whose FP16 stores are checked around a forward when `half`.
    fault_modules: Vec<(&'static str, Arc<CudaModule>)>,
}

impl Runtime {
    fn new(ordinal: usize, runtime: &Path) -> Result<Rc<Self>> {
        let device = Device::new(ordinal)?;
        let ops = super::ops::Ops::new(&device.ctx)?;
        let blas = Blas::new(
            &device,
            &ops,
            runtime,
            Rc::new(super::closure::Closure::new(false, "MAGI-2".into())),
        )?;
        let mhc = MhcOps::new(&device.ctx)?;
        let act = super::cubin::module(&device.ctx, "act")?;
        let norm = super::cubin::module(&device.ctx, "norm")?;
        let moe_ffn = super::cubin::module(&device.ctx, "moe_ffn")?;
        let route = super::cubin::module(&device.ctx, "moe_route")?;
        let mixes_rows = super::cubin::module(&device.ctx, "mhc_mixes_rows")?;
        let kernels = Kernels {
            norm: super::cubin::bind(&norm, "norm", "rms_norm_offset_f32w")?,
            rotary_q: super::cubin::bind(&norm, "norm", "rmsnorm_offset_rotary_q_f32")?,
            rotary_kv: super::cubin::bind(&norm, "norm", "rmsnorm_offset_rotary_kv_f32")?,
            swiglu: super::cubin::bind(&act, "act", "swiglu_clamped_interleaved")?,
            gate: super::cubin::bind(&act, "act", "sigmoid_gate_heads")?,
            add: super::cubin::bind(&act, "act", "residual_scale")?,
            adapter: super::cubin::bind(&act, "act", "add_bias_f32_head_to_bf16")?,
            norm_f32x: super::cubin::bind(&norm, "norm", "rms_norm_offset_f32x")?,
            residual: super::cubin::bind(&act, "act", "residual_add_f32_bf16")?,
            route: super::cubin::bind(&route, "moe_route", "moe_route_heads_sigmoid_f32")?,
            slot_counts: super::cubin::bind(&route, "moe_route", "moe_route_slot_counts")?,
            slot_scatter: super::cubin::bind(&route, "moe_route", "moe_route_slot_scatter")?,
            group_order: super::cubin::bind(&route, "moe_route", "moe_route_group_order")?,
            experts: super::cubin::bind(&moe_ffn, "moe_ffn", "moe_head_expert_ffn_t64")?,
            combine_range: super::cubin::bind(&moe_ffn, "moe_ffn", "moe_combine_ordered_range")?,
            mixes: super::cubin::bind(
                &mixes_rows,
                "mhc_mixes_rows",
                "mhc_mixes_rows_column_first",
            )?,
        };
        // `cubin::module` returns the instance a holder keeps, so `mhc` is the module `MhcOps` of this
        // context runs.
        let fault_modules = vec![
            ("act", act.clone()),
            ("norm", norm.clone()),
            ("mhc", super::cubin::module(&device.ctx, "mhc")?),
            ("moe_route", super::cubin::module(&device.ctx, "moe_route")?),
            ("moe_ffn", moe_ffn.clone()),
            ("mhc_mixes_rows", mixes_rows.clone()),
        ];
        Ok(Rc::new(Self {
            half: device.info.arch.fp16_stored_half(),
            device,
            blas,
            mhc,
            kernels,
            fault_modules,
        }))
    }

    /// Zeroes the FP16 store flag of every checked module when `half`.
    fn prepare_faults(&self, s: &Arc<CudaStream>) -> Result<()> {
        for (_, module) in &self.fault_modules {
            super::cubin::prepare_fp16_store_at(self.half, s, module)?;
        }
        Ok(())
    }

    /// Errors, naming `label` and the module, when an FP16 store overflowed since `prepare_faults`.
    fn finish_faults(&self, s: &Arc<CudaStream>, label: &str) -> Result<()> {
        for (name, module) in &self.fault_modules {
            super::cubin::finish_fp16_store_at(
                self.half,
                s,
                module,
                &format!("{label} {name} output"),
            )?;
        }
        Ok(())
    }

    /// 16-bit device values to F32: FP16 bits when `half`, else BF16.
    fn widen(&self, values: &[bf16]) -> Vec<f32> {
        if self.half {
            values
                .iter()
                .map(|v| f32::from(half::f16::from_bits(v.to_bits())))
                .collect()
        } else {
            values.iter().map(|&v| f32::from(v)).collect()
        }
    }
}

impl Layer {
    /// Loads layer `layer` of the preview checkpoint `preview` described by the publisher's
    /// `configs/magi2_preview.json` at `config`, onto device `ordinal`.
    pub fn open(
        preview: &Path,
        config: &Path,
        layer: usize,
        ordinal: usize,
        runtime: &Path,
    ) -> Result<Self> {
        let spec = Magi2Spec::read(config)?;
        let checkpoint = MappedCheckpoint::open(preview)?;
        let manifest = checkpoint.magi2_preview_manifest(&spec)?;
        Self::load(
            Runtime::new(ordinal, runtime)?,
            (&spec, &checkpoint, &manifest),
            preview,
            (layer, Placement::Device),
        )
    }

    /// The non-expert weights of layer `layer` of the preview checkpoint as the device holds
    /// them, by name: FP16 below sm80 when `half`, each mHC `fn` folded with its weight set's
    /// norm (`mhc.<site>.fn.<set>`), the biases joined (`mhc.<site>.base`) and the alphas scaled
    /// (`mhc.<site>.scale`).
    fn host_tables(
        half: bool,
        (spec, checkpoint): (&Magi2Spec, &MappedCheckpoint),
        layer: usize,
    ) -> Result<Vec<(String, Vec<u8>)>> {
        let is_moe = spec.moe.layers.contains(&layer);
        let sets = spec.modalities(layer);
        let p = format!("block.layers.{layer}");
        let bytes = |name: &str| -> Result<Vec<u8>> {
            Ok(checkpoint.tensor(&format!("{p}.{name}"))?.data().to_vec())
        };
        let f32_bytes =
            |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let mut tables = Vec::new();
        let mut f32_names = vec![
            "attention.pre_norm.weight",
            "attention.q_norm.weight",
            "attention.k_norm.weight",
            "attention.sinks",
            "mlp.pre_norm.weight",
        ];
        let mut b16_names = vec![
            "attention.linear_g.weight",
            "attention.linear_qkv.weight",
            "attention.linear_proj.weight",
        ];
        if is_moe {
            f32_names.extend(["mlp.moe_mlp.gate", "mlp.moe_mlp.router.expert_bias_ema"]);
            b16_names.extend([
                "mlp.split_linear.weight",
                "mlp.merge_linear.weight",
                "mlp.shared_expert_fc1.weight",
                "mlp.shared_expert_fc2.weight",
                "mlp.modality_specific_shared_expert_fc1.weight",
                "mlp.modality_specific_shared_expert_fc2.weight",
            ]);
        } else {
            b16_names.extend(["mlp.up_gate_proj.weight", "mlp.down_proj.weight"]);
        }
        for name in f32_names {
            tables.push((name.to_string(), f32_bytes(&f32s(&bytes(name)?))));
        }
        for name in b16_names {
            let mut table = bf16s(&bytes(name)?);
            if half {
                crate::tensors::bf16_table_to_runtime_half(&format!("{p}.{name}"), &mut table)?;
            }
            tables.push((
                name.to_string(),
                table
                    .iter()
                    .flat_map(|v| v.to_bits().to_le_bytes())
                    .collect(),
            ));
        }
        let wide = spec.streams * spec.hidden;
        let mixes = 2 * spec.streams + spec.streams * spec.streams;
        let matmul_scale = (1.0f64 / (wide as f64).sqrt()) as f32;
        let norm_weight = f32s(&bytes("mhc_norm.weight")?);
        ensure!(
            norm_weight.len() == sets * wide,
            "mhc_norm.weight holds {} values, expected {}",
            norm_weight.len(),
            sets * wide
        );
        for name in ["attn", "mlp"] {
            let phi = f32s(&bytes(&format!("mhc_phi_fused_{name}"))?);
            ensure!(phi.len() == wide * mixes, "mhc_phi_fused_{name} extent");
            for set in 0..sets {
                let weight = &norm_weight[set * wide..(set + 1) * wide];
                let mut folded = vec![0f32; mixes * wide];
                for (i, &w) in weight.iter().enumerate() {
                    let factor = w + 1.0;
                    for c in 0..mixes {
                        folded[c * wide + i] = phi[i * mixes + c] * factor;
                    }
                }
                tables.push((format!("mhc.{name}.fn.{set}"), f32_bytes(&folded)));
            }
            let mut base = f32s(&bytes(&format!("mhc_bias_pre_{name}"))?);
            base.extend(f32s(&bytes(&format!("mhc_bias_post_{name}"))?));
            base.extend(f32s(&bytes(&format!("mhc_bias_res_{name}"))?));
            ensure!(
                base.len() == mixes,
                "mhc biases of {name} hold {} values",
                base.len()
            );
            tables.push((format!("mhc.{name}.base"), f32_bytes(&base)));
            let mut scale = Vec::with_capacity(3);
            for stage in ["pre", "post", "res"] {
                let value = f32s(&bytes(&format!("mhc_alpha_{stage}_{name}"))?);
                ensure!(value.len() == 1, "mhc_alpha_{stage}_{name} is not a scalar");
                scale.push(value[0] * matmul_scale);
            }
            tables.push((format!("mhc.{name}.scale"), f32_bytes(&scale)));
        }
        Ok(tables)
    }

    /// The weights of this layer when they stay on the device.
    fn resident(&self) -> Option<&Weights> {
        match &self.home {
            Home::Device(w) => Some(w.as_ref()),
            Home::Pinned(..) | Home::Mapped => None,
        }
    }

    /// This layer's weights uploaded on `s` from pinned host memory or the checkpoint; `None` when
    /// they stay on the device.
    fn streamed(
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

    /// `Weights` of layer `layer` uploaded on `s` from the `host_tables` that `table` returns by
    /// name; each table stays live and unchanged until the copies on `s` complete.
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
            // SAFETY: `bytes` stays live and unchanged through the copy (the caller's contract).
            unsafe { htod_async(ptr_mut(&mut device, s), bytes, s)? };
            Ok(device)
        }
        let f32_table = |name: &str| upload::<f32>(table(name)?, name, s);
        let b16_table = |name: &str| upload::<bf16>(table(name)?, name, s);
        let site = |name: &str| -> Result<MhcSite> {
            Ok(MhcSite {
                fns: (0..spec.modalities(layer))
                    .map(|set| f32_table(&format!("mhc.{name}.fn.{set}")))
                    .collect::<Result<_>>()?,
                base: f32_table(&format!("mhc.{name}.base"))?,
                scale: f32_table(&format!("mhc.{name}.scale"))?,
            })
        };
        let sinks = f32_table("attention.sinks")?;
        ensure!(
            spec.sink_tokens == 1 && sinks.len() == spec.heads,
            "MAGI-2 attention sinks: {} tokens, {} logits for {} heads",
            spec.sink_tokens,
            sinks.len(),
            spec.heads
        );
        Ok(Weights {
            attention_norm: f32_table("attention.pre_norm.weight")?,
            linear_g: b16_table("attention.linear_g.weight")?,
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
                    shared_fc1: b16_table("mlp.shared_expert_fc1.weight")?,
                    shared_fc2: b16_table("mlp.shared_expert_fc2.weight")?,
                    modality_fc1: b16_table("mlp.modality_specific_shared_expert_fc1.weight")?,
                    modality_fc2: b16_table("mlp.modality_specific_shared_expert_fc2.weight")?,
                    gate: f32_table("mlp.moe_mlp.gate")?,
                    bias: f32_table("mlp.moe_mlp.router.expert_bias_ema")?,
                }))
            } else {
                Mlp::Dense {
                    up_gate: b16_table("mlp.up_gate_proj.weight")?,
                    down: b16_table("mlp.down_proj.weight")?,
                }
            },
            sites: [site("attn")?, site("mlp")?],
        })
    }

    fn load(
        rt: Rc<Runtime>,
        (spec, checkpoint, manifest): (&Magi2Spec, &MappedCheckpoint, &TensorManifest),
        preview: &Path,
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
                || (moe.heads * EXPERT_WIDTH == hidden
                    && moe.expert_ffn.is_multiple_of(EXPERT_CHUNK)
                    && moe.shared_ffn == moe.modality_ffn
                    && moe.top_k <= 16
                    && moe.experts <= 256),
            "MAGI-2 MoE shape outside the kernels: {moe:?}"
        );
        if is_moe {
            let bytes = expert_shared_bytes();
            let optin = super::optin_shared_bytes(&rt.device.ctx)?;
            ensure!(
                bytes <= optin,
                "moe_head_expert_ffn needs {bytes} shared bytes, the device allows {optin}"
            );
            super::set_max_dynamic_shared_bytes(&rt.kernels.experts, u32::try_from(bytes)?)?;
        }
        ensure!(
            spec.kv_heads == spec.heads,
            "MAGI-2 layer expects one KV head per query head"
        );
        Ok(Self {
            rt,
            home,
            experts: if is_moe {
                Some(ExpertFiles::open(preview, manifest, &p)?)
            } else {
                None
            },
            index: layer,
            sets,
            streams,
            hidden,
            heads: spec.heads,
            head_dim: spec.head_dim,
            ffn: if is_moe {
                moe.shared_ffn
            } else {
                spec.dense_ffn
            },
            rotary: 3 * (spec.head_dim / 8) * 2,
            moe: spec.moe.clone(),
        })
    }

    /// Weight sets of this layer: 3 (video, audio, text) or 1.
    pub fn sets(&self) -> usize {
        self.sets
    }

    /// 16-bit storage is FP16 on this device (CUDA below sm80).
    pub fn runtime_half(&self) -> bool {
        self.rt.half
    }

    /// One layer step on the multi-stream residual `hidden` (`[rows, streams * hidden]`, BF16,
    /// tokens grouped by modality). `rope` is `[rows, 96]` F32 `[sin | cos]` per token.
    /// `ranges` lists `(first row, rows, modality)` covering every row once; a weight group of
    /// one set serves every modality. Attention runs within each `(first row, rows)` of `sequences`,
    /// which cover the rows in order. A MoE layer reads its routed experts through `pool`.
    /// Returns the residual in F32; with FP16 storage every 16-bit store is checked and a
    /// non-finite or out-of-range store is an error.
    pub fn forward(
        &self,
        hidden: &[bf16],
        rope: &[f32],
        (ranges, sequences): RowRuns<'_>,
        pool: Option<&mut ExpertPool>,
    ) -> Result<Vec<f32>> {
        let wide = self.streams * self.hidden;
        ensure!(
            !hidden.is_empty() && hidden.len().is_multiple_of(wide),
            "MAGI-2 residual holds {} values, not a multiple of {wide}",
            hidden.len()
        );
        let rows = hidden.len() / wide;
        ensure!(
            rope.len() == rows * self.rotary,
            "MAGI-2 RoPE table holds {} values for {rows} rows of {}",
            rope.len(),
            self.rotary
        );
        let mut covered = vec![false; rows];
        for &(start, len, modality) in ranges {
            ensure!(
                len > 0 && start + len <= rows && modality < MODALITIES,
                "MAGI-2 row range ({start}, {len}, {modality}) outside {rows} rows and {MODALITIES} modalities"
            );
            for flag in &mut covered[start..start + len] {
                ensure!(!*flag, "MAGI-2 row ranges overlap");
                *flag = true;
            }
        }
        ensure!(
            covered.iter().all(|&c| c),
            "MAGI-2 row ranges leave rows uncovered"
        );
        ensure!(
            sequences.iter().try_fold(0, |next, &(start, len)| {
                (start == next && len > 0).then_some(start + len)
            }) == Some(rows),
            "MAGI-2 attention sequences {sequences:?} do not cover {rows} rows in order"
        );
        let s = self.rt.device.stream.clone();
        let mut input = hidden.to_vec();
        if self.rt.half {
            crate::tensors::bf16_table_to_runtime_half("MAGI-2 residual input", &mut input)?;
        }
        self.rt.prepare_faults(&s)?;
        let mut state = s.clone_htod(&input)?;
        let mut next = s.alloc_zeros::<bf16>(rows * wide)?;
        let table = s.clone_htod(rope)?;
        let mut work = Work::new(&s, rows, self)?;
        self.step(
            &s,
            (&mut state, &mut next),
            &table,
            (ranges, sequences),
            pool,
            (
                self.resident()
                    .context("a single-layer forward runs resident weights")?,
                &mut work,
            ),
        )?;
        self.rt.finish_faults(&s, "MAGI-2 layer")?;
        let out = s.clone_dtoh(&state)?;
        Ok(self.rt.widen(&out))
    }

    /// The layer on device: `state` holds the residual in and out, `next` is scratch. `ranges`
    /// are validated `(first row, rows, modality)` runs; attention runs within each
    /// `(first row, rows)` sequence. Row-local work runs in passes of `MLP_ROWS` rows.
    fn step(
        &self,
        s: &Arc<CudaStream>,
        (state, next): (&mut CudaSlice<bf16>, &mut CudaSlice<bf16>),
        table: &CudaSlice<f32>,
        (ranges, sequences): RowRuns<'_>,
        pool: Option<&mut ExpertPool>,
        (w, work): (&Weights, &mut Work),
    ) -> Result<()> {
        let shared: Vec<_> = ranges.iter().map(|&r| in_sets(r, self.sets)).collect();
        self.attention_half(s, (state, next), table, (&shared, sequences), (w, work))?;
        match &w.mlp {
            Mlp::Dense { up_gate, down } => {
                self.mlp_half(s, (next, state), &shared, (up_gate, down), (w, work))
            }
            Mlp::Moe(moe) => {
                let pool = pool.context("a MoE layer runs with an expert pool")?;
                self.moe_half(s, (next, state), (&shared, ranges), (moe, pool), (w, work))
            }
        }
    }

    /// mHC pre-attention mix, attention with sinks within each `(first row, rows)` sequence and
    /// its output gate, `linear_proj`, and the mHC update of `state` into `next`.
    fn attention_half(
        &self,
        s: &Arc<CudaStream>,
        (state, next): (&CudaSlice<bf16>, &mut CudaSlice<bf16>),
        table: &CudaSlice<f32>,
        (ranges, sequences): RowRuns<'_>,
        (w, work): (&Weights, &mut Work),
    ) -> Result<()> {
        let h = self.hidden;
        let q = self.heads * self.head_dim;
        let rows = work.rows;
        self.mix(s, state, &w.sites[0], ranges, work)?;
        for (c0, c1) in passes(rows) {
            self.collapse(s, state, work, (c0, c1 - c0))?;
            for (a, b, set) in chunk_parts(ranges, (c0, c1)) {
                let local = (a - c0, b - a, set);
                self.norm(
                    s,
                    (&work.collapsed, &mut work.normed),
                    &w.attention_norm,
                    local,
                )?;
                self.linear_rows(
                    s,
                    &w.linear_g,
                    (&work.normed, h, a - c0),
                    (&mut work.gate, self.heads, a),
                    (b - a, set),
                )?;
                self.linear_rows(
                    s,
                    &w.linear_qkv,
                    (&work.normed, h, a - c0),
                    (&mut work.qkv, 3 * q, a - c0),
                    (b - a, set),
                )?;
                self.rotary(s, (table, w), work, (a, b - a, set), c0)?;
            }
        }
        let mut flash = Flash::new(s.clone(), rows, self.heads, self.heads, self.head_dim)?;
        for &(start, len) in sequences {
            flash.run_masked_with_offsets(
                Query {
                    q: &work.q,
                    q_row_stride: q,
                    k: &work.k,
                    v: &work.v,
                    out: &mut work.attention,
                    shape: Shape {
                        rows: len,
                        start: 0,
                        q_heads: self.heads,
                        kv_heads: self.heads,
                        capacity: rows,
                        head_dim: self.head_dim,
                        causal: false,
                        window_left: None,
                    },
                    keys: len,
                    prefix: None,
                    image_blocks: None,
                },
                [
                    start * q,
                    start * self.head_dim,
                    start * self.head_dim,
                    start * q,
                ],
            )?;
            flash.apply_sinks_f32(&w.sinks, (&mut work.attention, start), len, self.heads)?;
        }
        self.gate(s, work)?;
        for (c0, c1) in passes(rows) {
            for (a, b, set) in chunk_parts(ranges, (c0, c1)) {
                self.linear_rows(
                    s,
                    &w.linear_proj,
                    (&work.attention, q, a),
                    (&mut work.out, h, a - c0),
                    (b - a, set),
                )?;
            }
            self.update(s, (state, &mut *next), work, (c0, c1 - c0))?;
        }
        Ok(())
    }

    /// mHC pre-MLP mix, swiglu7 MLP, and the mHC update of `state` into `next`.
    fn mlp_half(
        &self,
        s: &Arc<CudaStream>,
        (state, next): (&CudaSlice<bf16>, &mut CudaSlice<bf16>),
        ranges: &[(usize, usize, usize)],
        (up_gate, down): (&CudaSlice<bf16>, &CudaSlice<bf16>),
        (w, work): (&Weights, &mut Work),
    ) -> Result<()> {
        let h = self.hidden;
        self.mix(s, state, &w.sites[1], ranges, work)?;
        for (c0, c1) in passes(work.rows) {
            self.collapse(s, state, work, (c0, c1 - c0))?;
            let parts = chunk_parts(ranges, (c0, c1));
            for &(a, b, set) in &parts {
                let local = (a - c0, b - a, set);
                self.norm(s, (&work.collapsed, &mut work.normed), &w.mlp_norm, local)?;
                self.linear_rows(
                    s,
                    up_gate,
                    (&work.normed, h, a - c0),
                    (&mut work.up, 2 * self.ffn, a - c0),
                    (b - a, set),
                )?;
            }
            self.swiglu(s, (&work.up, &mut work.act), c1 - c0, self.ffn)?;
            for &(a, b, set) in &parts {
                self.linear_rows(
                    s,
                    down,
                    (&work.act, self.ffn, a - c0),
                    (&mut work.out, h, a - c0),
                    (b - a, set),
                )?;
            }
            self.update(s, (state, &mut *next), work, (c0, c1 - c0))?;
        }
        Ok(())
    }

    /// mHC pre-MLP mix (weight sets of `shared`), then `MultiHeadMoELayer.forward` with the
    /// per-modality norm and modality experts of `modal`: `out = merge(moe(split(n))) +
    /// (shared_fc2(a) + modality_fc2(b))` with `[a | b] = swiglu7([shared_fc1(n) |
    /// modality_fc1(n)])`, each sum rounded to BF16; then the mHC update of `state` into `next`.
    fn moe_half(
        &self,
        s: &Arc<CudaStream>,
        (state, next): (&CudaSlice<bf16>, &mut CudaSlice<bf16>),
        (shared, modal): SetRuns<'_>,
        (weights, pool): (&MoeWeights, &mut ExpertPool),
        (w, work): (&Weights, &mut Work),
    ) -> Result<()> {
        let (h, ffn, rows) = (self.hidden, self.ffn, work.rows);
        self.mix(s, state, &w.sites[1], shared, work)?;
        for (c0, c1) in passes(rows) {
            self.collapse(s, state, work, (c0, c1 - c0))?;
            let m = work.moe.as_mut().context("MoE work buffers")?;
            let parts = chunk_parts(modal, (c0, c1));
            for &(a, b, set) in &parts {
                let local = (a - c0, b - a, set);
                self.norm(s, (&work.collapsed, &mut work.normed), &w.mlp_norm, local)?;
                let x = (&work.normed, h, a - c0);
                self.linear_rows(s, &weights.split, x, (&mut m.input, h, a), (b - a, 0))?;
                let up = (&mut work.up, 2 * ffn, a - c0);
                self.linear_rows(s, &weights.shared_fc1, x, up, (b - a, 0))?;
                let up = (&mut m.up, 2 * ffn, a - c0);
                self.linear_rows(s, &weights.modality_fc1, x, up, (b - a, set))?;
            }
            self.swiglu(s, (&work.up, &mut work.act), c1 - c0, ffn)?;
            self.swiglu(s, (&m.up, &mut m.act), c1 - c0, ffn)?;
            for &(a, b, set) in &parts {
                let shared_out = (&mut m.shared, h, a - c0);
                self.linear_rows(
                    s,
                    &weights.shared_fc2,
                    (&work.act, ffn, a - c0),
                    shared_out,
                    (b - a, 0),
                )?;
                let modal_out = (&mut m.modal, h, a - c0);
                self.linear_rows(
                    s,
                    &weights.modality_fc2,
                    (&m.act, ffn, a - c0),
                    modal_out,
                    (b - a, set),
                )?;
            }
            let count = (c1 - c0) * h;
            self.add(
                s,
                ((&m.shared, 0), (&m.modal, 0)),
                (&mut m.side, c0 * h),
                count,
            )?;
        }
        let m = work.moe.as_mut().context("MoE work buffers")?;
        self.experts(s, weights, (m, pool), rows)?;
        for (c0, c1) in passes(rows) {
            let m = work.moe.as_mut().context("MoE work buffers")?;
            let merged = (&mut m.merged, h, 0);
            self.linear_rows(s, &weights.merge, (&m.routed, h, c0), merged, (c1 - c0, 0))?;
            let count = (c1 - c0) * h;
            self.add(
                s,
                ((&m.merged, 0), (&m.side, c0 * h)),
                (&mut work.out, 0),
                count,
            )?;
            self.update(s, (state, &mut *next), work, (c0, c1 - c0))?;
        }
        Ok(())
    }

    /// `m.routed` from `m.input`: per head of 256 values, F32 router logits, sigmoid scores,
    /// top-k of score + bias, L1-normalised scores times `route_scale`; every assignment's
    /// expert FFN times its probability rounded to BF16; per (token, head) the contributions
    /// summed in BF16 in ascending expert order. The per-slot counts are read back (the ids stay
    /// on the device); the union of routed slots runs in ascending slot order, `pool.pass_slots()`
    /// slots per pass, each pass's slots held by `pool`.
    fn experts(
        &self,
        s: &Arc<CudaStream>,
        weights: &MoeWeights,
        (m, pool): (&mut MoeWork, &mut ExpertPool),
        rows: usize,
    ) -> Result<()> {
        let (heads, experts, k) = (self.moe.heads, self.moe.experts, self.moe.top_k);
        let groups = rows * heads;
        let i32_of = |v: usize| -> Result<i32> { Ok(i32::try_from(v)?) };
        let upload = |v: &[i32]| -> Result<CudaSlice<i32>> { Ok(s.clone_htod(v)?) };
        unsafe {
            s.launch_builder(&self.rt.kernels.route)
                .arg(&ptr(&m.input, s))
                .arg(&ptr(&weights.gate, s))
                .arg(&ptr(&weights.bias, s))
                .arg(&ptr_mut(&mut m.ids, s))
                .arg(&ptr_mut(&mut m.probs, s))
                .arg(&i32_of(rows)?)
                .arg(&i32_of(heads)?)
                .arg(&i32_of(experts)?)
                .arg(&i32_of(EXPERT_WIDTH)?)
                .arg(&i32_of(k)?)
                .arg(&self.moe.route_scale)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(groups)?, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        let slots = heads * experts;
        let assignments = groups * k;
        let across = |n: usize| -> Result<LaunchConfig> {
            Ok(LaunchConfig {
                grid_dim: (u32::try_from(n.div_ceil(256))?, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        };
        s.memset_zeros(&mut m.counts)?;
        s.memset_zeros(&mut m.fault)?;
        unsafe {
            s.launch_builder(&self.rt.kernels.slot_counts)
                .arg(&ptr(&m.ids, s))
                .arg(&ptr_mut(&mut m.counts, s))
                .arg(&ptr_mut(&mut m.fault, s))
                .arg(&i64::try_from(assignments)?)
                .arg(&i32_of(heads)?)
                .arg(&i32_of(experts)?)
                .arg(&i32_of(k)?)
                .launch(across(assignments)?)?;
        }
        let counts: Vec<i32> = s.clone_dtoh(&m.counts)?;
        let fault: Vec<i32> = s.clone_dtoh(&m.fault)?;
        ensure!(
            fault[0] == 0,
            "MAGI-2 router chose an expert outside 0..{experts}"
        );
        let mut offset = vec![0usize; slots + 1];
        for q in 0..slots {
            offset[q + 1] = offset[q] + usize::try_from(counts[q])?;
        }
        ensure!(
            offset[slots] == assignments,
            "MAGI-2 routing counted {} of {assignments} assignments",
            offset[slots]
        );
        let starts = offset[..slots]
            .iter()
            .map(|&o| i32_of(o))
            .collect::<Result<Vec<_>>>()?;
        s.memcpy_htod(&starts, &mut m.fill)?;
        unsafe {
            s.launch_builder(&self.rt.kernels.slot_scatter)
                .arg(&ptr(&m.ids, s))
                .arg(&ptr_mut(&mut m.fill, s))
                .arg(&ptr_mut(&mut m.token, s))
                .arg(&ptr_mut(&mut m.row, s))
                .arg(&ptr_mut(&mut m.place, s))
                .arg(&i64::try_from(assignments)?)
                .arg(&i32_of(heads)?)
                .arg(&i32_of(experts)?)
                .arg(&i32_of(k)?)
                .launch(across(assignments)?)?;
            s.launch_builder(&self.rt.kernels.group_order)
                .arg(&ptr(&m.ids, s))
                .arg(&ptr_mut(&mut m.order, s))
                .arg(&i64::try_from(groups)?)
                .arg(&i32_of(k)?)
                .launch(across(groups)?)?;
        }
        let (token, row, order) = (&m.token, &m.row, &m.order);
        let union: Vec<usize> = (0..slots).filter(|&q| offset[q + 1] > offset[q]).collect();
        let files = self
            .experts
            .as_ref()
            .context("MAGI-2 MoE layer without expert shards")?;
        pool.begin_layer(self.index, &union);
        let mut last_entries = Vec::new();
        let budget = m.contrib.len() / EXPERT_WIDTH;
        let passes = assignment_passes(&union, &offset, pool.pass_slots(), budget)?;
        s.memset_zeros(&mut m.routed)?;
        let mut next = match passes.first() {
            Some(&(a, b)) => Some(pool.prepare(files, self.index, &union[a..b])?),
            None => None,
        };
        for (i, &(first, end)) in passes.iter().enumerate() {
            let pass = &union[first..end];
            let prepared = next.take().context("expert pass was not prepared")?;
            let entries = pool.commit(s, prepared)?;
            last_entries.clone_from(&entries);
            let (mut tile_slot, mut tile_entry) = (vec![], vec![]);
            let (mut tile_start, mut tile_count) = (vec![], vec![]);
            for (&slot, &entry) in pass.iter().zip(&entries) {
                let mut a = offset[slot];
                while a < offset[slot + 1] {
                    let n = (offset[slot + 1] - a).min(EXPERT_TILE);
                    tile_slot.push(i32_of(slot)?);
                    tile_entry.push(i32_of(entry)?);
                    tile_start.push(i32_of(a)?);
                    tile_count.push(i32_of(n)?);
                    a += n;
                }
            }
            let base = offset[pass[0]];
            let count = offset[pass[pass.len() - 1] + 1] - base;
            let tiles = u32::try_from(tile_slot.len())?;
            let (tile_slot, tile_entry) = (upload(&tile_slot)?, upload(&tile_entry)?);
            let (tile_start, tile_count) = (upload(&tile_start)?, upload(&tile_count)?);
            unsafe {
                s.launch_builder(&self.rt.kernels.experts)
                    .arg(&ptr(&m.input, s))
                    .arg(&ptr(&pool.entries[0], s))
                    .arg(&ptr(&pool.entries[1], s))
                    .arg(&ptr(&pool.entries[2], s))
                    .arg(&ptr(&tile_slot, s))
                    .arg(&ptr(&tile_entry, s))
                    .arg(&ptr(&tile_start, s))
                    .arg(&ptr(&tile_count, s))
                    .arg(&ptr(token, s))
                    .arg(&ptr(&m.probs, s))
                    .arg(&ptr(row, s))
                    .arg(&ptr_mut(&mut m.contrib, s))
                    .arg(&i64::try_from(base)?)
                    .arg(&i32_of(heads)?)
                    .arg(&i32_of(experts)?)
                    .arg(&i32_of(EXPERT_WIDTH)?)
                    .arg(&i32_of(self.moe.expert_ffn)?)
                    .launch(LaunchConfig {
                        grid_dim: (tiles, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: u32::try_from(expert_shared_bytes())?,
                    })?;
                s.launch_builder(&self.rt.kernels.combine_range)
                    .arg(&ptr(&m.contrib, s))
                    .arg(&ptr(order, s))
                    .arg(&ptr(&m.place, s))
                    .arg(&ptr_mut(&mut m.routed, s))
                    .arg(&i64::try_from(groups)?)
                    .arg(&i32_of(k)?)
                    .arg(&i32_of(EXPERT_WIDTH)?)
                    .arg(&i64::try_from(base)?)
                    .arg(&i64::try_from(count)?)
                    .launch(grid(groups * EXPERT_WIDTH)?)?;
            }
            if let Some(&(a, b)) = passes.get(i + 1) {
                next = Some(pool.prepare(files, self.index, &union[a..b])?);
            }
        }
        pool.prefetch(s, self.index, &last_entries)?;
        Ok(())
    }

    /// `y = bf16(a + b)` over `count` values.
    fn add(
        &self,
        s: &Arc<CudaStream>,
        ((a, a_at), (b, b_at)): (Offset<'_>, Offset<'_>),
        (y, y_at): (&mut CudaSlice<bf16>, usize),
        count: usize,
    ) -> Result<()> {
        ensure!(
            a_at + count <= a.len() && b_at + count <= b.len() && y_at + count <= y.len(),
            "BF16 add of {count} values outside its buffers"
        );
        unsafe {
            s.launch_builder(&self.rt.kernels.add)
                .arg(&(ptr(a, s) + (a_at * 2) as u64))
                .arg(&(ptr(b, s) + (b_at * 2) as u64))
                .arg(&1.0f32)
                .arg(&(ptr_mut(y, s) + (y_at * 2) as u64))
                .arg(&(count as i64))
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(count.div_ceil(256))?, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    fn params(&self) -> HcParams {
        HcParams {
            mult: self.streams as u32,
            hidden: self.hidden as u32,
            iters: SINKHORN_ITERS,
            eps: SINKHORN_EPS,
            norm_eps: NORM_EPS,
        }
    }

    /// `pre`, `post` and `comb` of every row from the mHC site `site` (0 attention, 1 MLP), by
    /// `mhc_mixes_rows_column_first`.
    fn mix(
        &self,
        s: &Arc<CudaStream>,
        state: &CudaSlice<bf16>,
        site: &MhcSite,
        ranges: &[(usize, usize, usize)],
        work: &mut Work,
    ) -> Result<()> {
        let (h, n) = (self.hidden, self.streams);
        let (wide, mixes) = (n * h, 2 * n + n * n);
        ensure!(
            n == 4,
            "mhc_mixes_rows_column_first takes 4 streams, not {n}"
        );
        let p = self.params();
        for &(start, len, set) in ranges {
            let fns = &site.fns[set];
            ensure!(
                fns.len() == mixes * wide
                    && site.base.len() == mixes
                    && site.scale.len() == 3
                    && state.len() >= (start + len) * wide
                    && work.comb.len() >= (start + len) * n * n,
                "mHC mix extents differ at rows [{start}, {})",
                start + len
            );
            // SAFETY: every span lies inside its allocation (checked above), and all are ordered
            // on `s`.
            unsafe {
                s.launch_builder(&self.rt.kernels.mixes)
                    .arg(&(ptr(state, s) + (start * wide * 2) as u64))
                    .arg(&ptr(fns, s))
                    .arg(&ptr(&site.base, s))
                    .arg(&ptr(&site.scale, s))
                    .arg(&(n as i32))
                    .arg(&(h as i32))
                    .arg(&(p.iters as i32))
                    .arg(&p.eps)
                    .arg(&p.norm_eps)
                    .arg(&(ptr_mut(&mut work.pre, s) + (start * n * 4) as u64))
                    .arg(&(ptr_mut(&mut work.post, s) + (start * n * 4) as u64))
                    .arg(&(ptr_mut(&mut work.comb, s) + (start * n * n * 4) as u64))
                    .arg(&i32::try_from(len)?)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(len.div_ceil(4))?, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        Ok(())
    }

    /// `work.collapsed[r - c0] = sum_j pre[r, j] * state[r, j]` over the streams, for rows
    /// `r` of the pass `[c0, c0 + len)`.
    fn collapse(
        &self,
        s: &Arc<CudaStream>,
        state: &CudaSlice<bf16>,
        work: &mut Work,
        (c0, len): (usize, usize),
    ) -> Result<()> {
        let (h, n) = (self.hidden as u32, self.streams as u32);
        let rows = u32::try_from(len)?;
        self.rt.mhc.collapse(
            s,
            view(
                state,
                s,
                c0 * (n * h) as usize,
                [rows, n, h],
                [u64::from(n * h), u64::from(h), 1],
            )?,
            view(&work.pre, s, c0 * n as usize, [rows, n], [u64::from(n), 1])?,
            &mut TensorMut(view(&work.collapsed, s, 0, [rows, h], [u64::from(h), 1])?),
            false,
        )
    }

    /// `out[r] = h_res @ residual[r] + h_post ⊗ work.out[r - c0]` with BF16 coefficients, products
    /// and sum, for rows `r` of the pass `[c0, c0 + len)`.
    fn update(
        &self,
        s: &Arc<CudaStream>,
        (residual, out): (&CudaSlice<bf16>, &mut CudaSlice<bf16>),
        work: &Work,
        (c0, len): (usize, usize),
    ) -> Result<()> {
        let (h, n) = (self.hidden as u32, self.streams as u32);
        let rows = u32::try_from(len)?;
        let (wide, nn) = (c0 * (n * h) as usize, c0 * (n * n) as usize);
        self.rt.mhc.update(
            s,
            view(&work.out, s, 0, [rows, h], [u64::from(h), 1])?,
            view(
                residual,
                s,
                wide,
                [rows, n, h],
                [u64::from(n * h), u64::from(h), 1],
            )?,
            HcUpdate {
                post: view(&work.post, s, c0 * n as usize, [rows, n], [u64::from(n), 1])?,
                comb: view(
                    &work.comb,
                    s,
                    nn,
                    [rows, n, n],
                    [u64::from(n * n), u64::from(n), 1],
                )?,
                rounding: HcRounding::PostCombBf16,
                orientation: HcCombOrientation::Plain,
            },
            &mut TensorMut(view(
                out,
                s,
                wide,
                [rows, n, h],
                [u64::from(n * h), u64::from(h), 1],
            )?),
        )
    }

    /// `y[rows] = norm(x[rows]) * (weight[set] + 1)` over the hidden width.
    fn norm(
        &self,
        s: &Arc<CudaStream>,
        (x, y): (&CudaSlice<bf16>, &mut CudaSlice<bf16>),
        weight: &CudaSlice<f32>,
        (start, len, set): (usize, usize, usize),
    ) -> Result<()> {
        let h = self.hidden;
        let x_ptr = ptr(x, s) + (start * h * 2) as u64;
        let w_ptr = ptr(weight, s) + (set * h * 4) as u64;
        let y_ptr = ptr_mut(y, s) + (start * h * 2) as u64;
        unsafe {
            s.launch_builder(&self.rt.kernels.norm)
                .arg(&x_ptr)
                .arg(&(h as i64))
                .arg(&w_ptr)
                .arg(&y_ptr)
                .arg(&(h as i64))
                .arg(&i32::try_from(h)?)
                .arg(&NORM_EPS)
                .arg(&0i32)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(len)?, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// `y[y_row..y_row + len] = x[x_row..x_row + len] @ weight[set]^T` with weight set `set` of
    /// `[sets * output, input]`.
    fn linear_rows(
        &self,
        s: &Arc<CudaStream>,
        weight: &CudaSlice<bf16>,
        (x, input, x_row): (&CudaSlice<bf16>, usize, usize),
        (y, output, y_row): (&mut CudaSlice<bf16>, usize, usize),
        (len, set): (usize, usize),
    ) -> Result<()> {
        let (rows, out32, in32) = (
            u32::try_from(len)?,
            u32::try_from(output)?,
            u32::try_from(input)?,
        );
        let w = view(
            weight,
            s,
            set * output * input,
            [out32, in32],
            [u64::from(in32), 1],
        )?;
        let x = view(x, s, x_row * input, [rows, in32], [u64::from(in32), 1])?;
        let y = view(y, s, y_row * output, [rows, out32], [u64::from(out32), 1])?;
        if self.rt.half {
            self.rt
                .blas
                .linear_f16(as_f16(w)?, as_f16(x)?, &mut TensorMut(as_f16(y)?), false)
        } else {
            self.rt.blas.linear_bf16(w, x, &mut TensorMut(y))
        }
    }

    /// Per-head q/k norm with weight set `set`, RoPE from `table`, q token-major and k, v
    /// head-major `[heads, rows, head_dim]`.
    fn rotary(
        &self,
        s: &Arc<CudaStream>,
        (table, w): (&CudaSlice<f32>, &Weights),
        work: &mut Work,
        (start, len, set): (usize, usize, usize),
        qkv_row0: usize,
    ) -> Result<()> {
        let (heads, dim) = (self.heads, self.head_dim);
        let qkv_row0 = i32::try_from(qkv_row0)?;
        let q = heads * dim;
        let stride = (3 * q) as i64;
        let qkv = ptr(&work.qkv, s);
        let table = ptr(table, s);
        let (row0, rows) = (i32::try_from(start)?, i32::try_from(len)?);
        let (heads32, dim32, rotary) = (
            i32::try_from(heads)?,
            i32::try_from(dim)?,
            i32::try_from(self.rotary)?,
        );
        let config = LaunchConfig {
            grid_dim: (u32::try_from((len * heads).div_ceil(8))?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let q_norm = ptr(&w.q_norm, s) + (set * dim * 4) as u64;
        let k_norm = ptr(&w.k_norm, s) + (set * dim * 4) as u64;
        let q_out = ptr_mut(&mut work.q, s);
        let k_out = ptr_mut(&mut work.k, s);
        let v_out = ptr_mut(&mut work.v, s);
        let capacity = i32::try_from(work.rows)?;
        unsafe {
            s.launch_builder(&self.rt.kernels.rotary_q)
                .arg(&qkv)
                .arg(&stride)
                .arg(&q_norm)
                .arg(&table)
                .arg(&rotary)
                .arg(&row0)
                .arg(&qkv_row0)
                .arg(&rows)
                .arg(&heads32)
                .arg(&dim32)
                .arg(&NORM_EPS)
                .arg(&q_out)
                .launch(config)?;
            s.launch_builder(&self.rt.kernels.rotary_kv)
                .arg(&(qkv + (q * 2) as u64))
                .arg(&stride)
                .arg(&k_norm)
                .arg(&table)
                .arg(&rotary)
                .arg(&row0)
                .arg(&qkv_row0)
                .arg(&rows)
                .arg(&heads32)
                .arg(&dim32)
                .arg(&NORM_EPS)
                .arg(&k_out)
                .arg(&capacity)
                .arg(&(qkv + (2 * q * 2) as u64))
                .arg(&stride)
                .arg(&v_out)
                .launch(config)?;
        }
        Ok(())
    }

    /// `attention *= sigmoid(gate)` per head.
    fn gate(&self, s: &Arc<CudaStream>, work: &mut Work) -> Result<()> {
        let x = ptr_mut(&mut work.attention, s);
        let g = ptr(&work.gate, s);
        let rows = work.rows as i64;
        unsafe {
            s.launch_builder(&self.rt.kernels.gate)
                .arg(&x)
                .arg(&g)
                .arg(&rows)
                .arg(&i32::try_from(self.heads)?)
                .arg(&i32::try_from(self.head_dim)?)
                .launch(grid(work.rows * self.heads * self.head_dim)?)?;
        }
        Ok(())
    }

    /// `y = swiglu7(gu)` on the interleaved gate/linear columns, `[rows, inter]` out.
    fn swiglu(
        &self,
        s: &Arc<CudaStream>,
        (gu, y): (&CudaSlice<bf16>, &mut CudaSlice<bf16>),
        rows: usize,
        inter: usize,
    ) -> Result<()> {
        let gu = ptr(gu, s);
        let y = ptr_mut(y, s);
        unsafe {
            s.launch_builder(&self.rt.kernels.swiglu)
                .arg(&gu)
                .arg(&y)
                .arg(&(rows as i64))
                .arg(&i32::try_from(inter)?)
                .arg(&SWIGLU_ALPHA)
                .arg(&SWIGLU_LIMIT)
                .arg(&SWIGLU_OFFSET)
                .launch(grid(rows * inter)?)?;
        }
        Ok(())
    }
}

/// Modality of each `Tokens` row block: video, audio, text, reference image (video).
const KIND_MODALITY: [usize; 4] = [0, 1, 2, 0];

/// One packed sequence, rows `video | audio | text | image`: F32 features `[rows, in]` per block,
/// coords `[rows, 9]` and the diffusion time of each row.
pub struct Tokens<'a> {
    pub video: &'a [f32],
    pub audio: &'a [f32],
    pub text: &'a [f32],
    /// Reference-image rows `[rows, video_in]` (video modality) after the text; empty without one.
    pub image: &'a [f32],
    pub coords: &'a [f32],
    pub time: &'a [f32],
}

/// `PostAdapter` output of one sequence: F32 `[video rows, video_in]` and
/// `[audio rows, audio_in]`.
pub struct Velocity {
    pub video: Vec<f32>,
    pub audio: Vec<f32>,
}

/// The publisher's `Transformer` on one device: `PreAdapter` (F32 linears per modality, the
/// diffusion-time embedding over the leading `time_channels` columns, BF16 cast), every layer
/// and `PostAdapter` (F32 norm and linear for video and audio rows).
pub struct Model {
    rt: Rc<Runtime>,
    layers: Vec<Layer>,
    /// The preview checkpoint the streamed layers' weights are read from.
    checkpoint: MappedCheckpoint,
    spec: Magi2Spec,
    time_channels: usize,
    /// `(weight [streams * hidden, in], bias [streams * hidden])` of video, audio, text.
    embed: Vec<(CudaSlice<f32>, CudaSlice<f32>)>,
    /// `(norm weight [streams * hidden], linear [in, streams * hidden])` of video, audio.
    head: Vec<(CudaSlice<f32>, CudaSlice<f32>)>,
    bands: Vec<f32>,
}

impl Model {
    /// Loads every layer and both adapters of the preview checkpoint `preview` described by the
    /// publisher's `configs/magi2_preview.json` at `config`, onto device `ordinal`.
    pub fn open(preview: &Path, config: &Path, ordinal: usize, runtime: &Path) -> Result<Self> {
        let spec = Magi2Spec::read(config)?;
        let sampler = crate::magi2::SamplerConfig::read(config)?;
        let time_channels = sampler.time_channels;
        let checkpoint = MappedCheckpoint::open(preview)?;
        let manifest = checkpoint.magi2_preview_manifest(&spec)?;
        let rt = Runtime::new(ordinal, runtime)?;
        let placement = weight_placement(&rt, (&spec, &manifest), (&sampler, time_channels))?;
        let layers = (0..spec.layers)
            .map(|i| {
                Layer::load(
                    rt.clone(),
                    (&spec, &checkpoint, &manifest),
                    preview,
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
            head.push((
                upload(&format!("post_adapter.final_norm_{m}.weight"))?,
                upload(&format!("post_adapter.final_linear_{m}.weight"))?,
            ));
        }
        let bands = values("pre_adapter.rope.bands")?;
        let wide = spec.streams * spec.hidden;
        ensure!(
            bands.len() * 6 == 3 * (spec.head_dim / 8) * 2 && time_channels <= wide,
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

    /// The first dense layer and the first MoE layer.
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

    /// Device bytes reserved beside the expert pool for a forward of `rows` tokens: forward
    /// buffers, peak current+next streamed layer weights, Flash LSE, and step temporary buffers.
    fn reservation_bytes(&self, rows: usize) -> usize {
        let streamed: Vec<bool> = self.layers.iter().map(|l| l.resident().is_none()).collect();
        let pair = streamed_pair_bytes(&self.spec, &streamed);
        forward_reservation_bytes(&self.spec, self.time_channels, rows, pair)
    }

    /// The expert pool beside a forward of `packed` rows (both guidance branches at once) when
    /// free device memory leaves it two expert entries, else beside a forward of `split` rows
    /// (one branch a forward) when it leaves that, with `true` for the split. An error names the
    /// free bytes and both forwards' bytes when neither leaves two entries.
    pub fn expert_pool(&self, packed: usize, split: usize) -> Result<(ExpertPool, bool)> {
        let (_, moe) = self.layer_kinds()?;
        let files = moe
            .experts
            .as_ref()
            .context("MAGI-2 MoE layer without expert shards")?;
        let slot: usize = files.bytes.iter().map(|&b| b as usize).sum();
        let (free, _) = self.rt.device.ctx.mem_get_info()?;
        let (whole, half) = (
            self.reservation_bytes(packed),
            self.reservation_bytes(split),
        );
        let split_branches = branch_split(free, (whole, half), slot)
            .with_context(|| format!("MAGI-2 forwards of {packed} or {split} rows"))?;
        let keep = if split_branches { half } else { whole };
        Ok((ExpertPool::beside(moe, free, keep)?, split_branches))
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
            let features = [tokens.video, tokens.audio, tokens.text, tokens.image];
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
                len > 0 && tokens.coords.len() == len * 9 && tokens.time.len() == len,
                "sequence {index}: {len} rows, {} coords, {} times",
                tokens.coords.len(),
                tokens.time.len()
            );
            bounds.push((start, len));
            rope.extend(crate::magi2::rope_table(tokens.coords, &self.bands)?);
            time.extend_from_slice(tokens.time);
            start = at;
        }
        let rows = start;
        let s = self.rt.device.stream.clone();
        self.rt.prepare_faults(&s)?;
        let table = s.clone_htod(&rope)?;
        let leading = s.clone_htod(&crate::magi2::time_embedding(&time, self.time_channels))?;
        let adapted = s.alloc_zeros::<f32>(rows * wide)?;
        let (mut state, mut next) = (
            s.alloc_zeros::<bf16>(rows * wide)?,
            s.alloc_zeros::<bf16>(rows * wide)?,
        );
        let wide32 = u32::try_from(wide)?;
        for (&(row, len, m), &(owner, kind)) in ranges.iter().zip(&owners) {
            let tokens = &sequences[owner];
            let features = [tokens.video, tokens.audio, tokens.text, tokens.image][kind];
            let input = u32::try_from(ins[m])?;
            let x = s.clone_htod(features)?;
            let n = u32::try_from(len)?;
            self.rt.blas.linear_f32(
                view(
                    &self.embed[m].0,
                    &s,
                    0,
                    [wide32, input],
                    [u64::from(input), 1],
                )?,
                view(&x, &s, 0, [n, input], [u64::from(input), 1])?,
                &mut TensorMut(view(
                    &adapted,
                    &s,
                    row * wide,
                    [n, wide32],
                    [u64::from(wide32), 1],
                )?),
            )?;
            unsafe {
                s.launch_builder(&self.rt.kernels.adapter)
                    .arg(&(ptr(&adapted, &s) + (row * wide * 4) as u64))
                    .arg(&ptr(&self.embed[m].1, &s))
                    .arg(&(ptr(&leading, &s) + (row * self.time_channels * 4) as u64))
                    .arg(&(ptr_mut(&mut state, &s) + (row * wide * 2) as u64))
                    .arg(&(len as i64))
                    .arg(&i32::try_from(wide)?)
                    .arg(&i32::try_from(self.time_channels)?)
                    .launch(grid(len * wide)?)?;
            }
        }
        drop(adapted);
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
        let mut normed = s.alloc_zeros::<f32>(rows * wide)?;
        let mut out: Vec<Velocity> = sequences
            .iter()
            .map(|_| Velocity {
                video: Vec::new(),
                audio: Vec::new(),
            })
            .collect();
        for (&(row, len, m), &(owner, kind)) in ranges.iter().zip(&owners) {
            if kind >= self.head.len() {
                continue;
            }
            unsafe {
                s.launch_builder(&self.rt.kernels.norm)
                    .arg(&(ptr(&state, &s) + (row * wide * 2) as u64))
                    .arg(&(wide as i64))
                    .arg(&ptr(&self.head[m].0, &s))
                    .arg(&(ptr_mut(&mut normed, &s) + (row * wide * 4) as u64))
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
                    &self.head[m].1,
                    &s,
                    0,
                    [output, wide32],
                    [u64::from(wide32), 1],
                )?,
                view(&normed, &s, row * wide, [n, wide32], [u64::from(wide32), 1])?,
                &mut TensorMut(view(&y, &s, 0, [n, output], [u64::from(output), 1])?),
            )?;
            let values: Vec<f32> = s.clone_dtoh(&y)?;
            if m == 0 {
                out[owner].video = values;
            } else {
                out[owner].audio = values;
            }
        }
        self.rt.finish_faults(&s, "MAGI-2 model")?;
        Ok(out)
    }
}

/// Activation buffers of one forward over `rows` tokens. `k`, `v` are `[heads, rows, head_dim]`
/// plus `rows * head_dim` tail values, the extent a sequence window at a row offset spans;
/// `sequence` holds one sequence's attention output.
struct Work {
    rows: usize,
    pre: CudaSlice<f32>,
    post: CudaSlice<f32>,
    comb: CudaSlice<f32>,
    collapsed: CudaSlice<bf16>,
    normed: CudaSlice<bf16>,
    gate: CudaSlice<bf16>,
    qkv: CudaSlice<bf16>,
    q: CudaSlice<bf16>,
    k: CudaSlice<bf16>,
    v: CudaSlice<bf16>,
    attention: CudaSlice<bf16>,
    out: CudaSlice<bf16>,
    up: CudaSlice<bf16>,
    act: CudaSlice<bf16>,
    moe: Option<MoeWork>,
}

/// MoE MLP buffers: `up`/`act` of the modality experts, `[rows, hidden]` partial outputs,
/// routes `[rows, heads, top_k]` and one 256-wide contribution per route.
struct MoeWork {
    input: CudaSlice<bf16>,
    up: CudaSlice<bf16>,
    act: CudaSlice<bf16>,
    shared: CudaSlice<bf16>,
    modal: CudaSlice<bf16>,
    side: CudaSlice<bf16>,
    routed: CudaSlice<bf16>,
    merged: CudaSlice<bf16>,
    ids: CudaSlice<i32>,
    probs: CudaSlice<f32>,
    contrib: CudaSlice<bf16>,
    /// Routing tables: per-slot counts and fill cursors, an id-range fault flag, and per
    /// position token and assignment, and per group the assignments in expert order.
    counts: CudaSlice<i32>,
    fill: CudaSlice<i32>,
    fault: CudaSlice<i32>,
    token: CudaSlice<i32>,
    row: CudaSlice<i32>,
    order: CudaSlice<i32>,
    place: CudaSlice<i32>,
}

impl Work {
    /// One set of buffers serving a dense layer and a MoE layer of one model: the MoE layer's
    /// buffers with the MLP buffers sized for `MLP_ROWS` dense rows or every MoE row.
    fn shared(s: &Arc<CudaStream>, rows: usize, dense: &Layer, moe: &Layer) -> Result<Self> {
        ensure!(
            (dense.hidden, dense.streams, dense.heads, dense.head_dim)
                == (moe.hidden, moe.streams, moe.heads, moe.head_dim),
            "MAGI-2 dense and MoE layers differ in attention or stream shape"
        );
        let elements = rows.min(MLP_ROWS) * dense.ffn.max(moe.ffn);
        let mut work = Self::new(s, rows, moe)?;
        work.up = s.alloc_zeros(2 * elements)?;
        work.act = s.alloc_zeros(elements)?;
        Ok(work)
    }

    /// Bytes `shared` holds for `rows` tokens of `shape`, each buffer rounded up to `page` bytes.
    fn shared_bytes(rows: usize, shape: WorkShape, page: usize) -> usize {
        let (h, n, heads, dim) = (shape.hidden, shape.streams, shape.heads, shape.head_dim);
        let moe = shape;
        let q = heads * dim;
        let c = rows.min(MLP_ROWS);
        let elements = c * shape.dense_ffn.max(shape.ffn);
        let routes = rows * shape.route_heads * shape.top_k;
        let slots = shape.route_heads * shape.experts;
        let kv = (rows * heads + rows) * dim * 2;
        let (f32s, b16s, i32s) = (4, 2, 4);
        [
            rows * n * f32s,
            rows * n * f32s,
            rows * n * n * f32s,
            c * h * b16s,
            c * h * b16s,
            rows * heads * b16s,
            c * 3 * q * b16s,
            rows * q * b16s,
            kv,
            kv,
            rows * q * b16s,
            c * h * b16s,
            2 * elements * b16s,
            elements * b16s,
            rows * h * b16s,
            c * 2 * moe.ffn * b16s,
            c * moe.ffn * b16s,
            c * h * b16s,
            c * h * b16s,
            rows * h * b16s,
            rows * h * b16s,
            c * h * b16s,
            routes * i32s,
            routes * f32s,
            routes.div_ceil(CONTRIB_PASSES) * EXPERT_WIDTH * b16s,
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

    fn new(s: &Arc<CudaStream>, rows: usize, layer: &Layer) -> Result<Self> {
        let (h, n) = (layer.hidden, layer.streams);
        let q = layer.heads * layer.head_dim;
        let c = rows.min(MLP_ROWS);
        Ok(Self {
            rows,
            pre: s.alloc_zeros(rows * n)?,
            post: s.alloc_zeros(rows * n)?,
            comb: s.alloc_zeros(rows * n * n)?,
            collapsed: s.alloc_zeros(c * h)?,
            normed: s.alloc_zeros(c * h)?,
            gate: s.alloc_zeros(rows * layer.heads)?,
            qkv: s.alloc_zeros(c * 3 * q)?,
            q: s.alloc_zeros(rows * q)?,
            k: s.alloc_zeros((rows * layer.heads + rows) * layer.head_dim)?,
            v: s.alloc_zeros((rows * layer.heads + rows) * layer.head_dim)?,
            attention: s.alloc_zeros(rows * q)?,
            out: s.alloc_zeros(c * h)?,
            up: s.alloc_zeros(c * 2 * layer.ffn)?,
            act: s.alloc_zeros(c * layer.ffn)?,
            moe: match layer.experts {
                None => None,
                Some(_) => {
                    let routes = rows * layer.moe.heads * layer.moe.top_k;
                    Some(MoeWork {
                        input: s.alloc_zeros(rows * h)?,
                        up: s.alloc_zeros(c * 2 * layer.ffn)?,
                        act: s.alloc_zeros(c * layer.ffn)?,
                        shared: s.alloc_zeros(c * h)?,
                        modal: s.alloc_zeros(c * h)?,
                        side: s.alloc_zeros(rows * h)?,
                        routed: s.alloc_zeros(rows * h)?,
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
