use super::super::{TpuEvent, pjrt::MemoryKindInfo};
use super::*;
use crate::format::checkpoint::MappedCheckpoint;
use crate::models::minimax_h3::{AdalnTimeEmbedder, H3Spec, MODALITIES};
use anyhow::ensure;
use memmap2::MmapOptions;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use std::{fs::File, path::Path};

pub(crate) fn log_unaligned_scratch_once(unaligned: &[String]) {
    if !unaligned.is_empty() {
        eprintln!(
            "tpu: aligned scratch copy for odd-offset BF16 tensors ({}): {}",
            unaligned.len(),
            unaligned.join(", ")
        );
    }
}

pub(crate) fn h3_block_tensor_specs(spec: &H3Spec, prefix: &str) -> [(String, Vec<usize>); 10] {
    let d = spec.hidden;
    let w = spec.heads * spec.head_dim;
    let hd = spec.head_dim;
    let f = spec.ffn;
    [
        (format!("{prefix}.norm1.weight"), vec![d]),
        (format!("{prefix}.attn.to_q.weight"), vec![w, d]),
        (format!("{prefix}.attn.to_k.weight"), vec![w, d]),
        (format!("{prefix}.attn.to_v.weight"), vec![w, d]),
        (format!("{prefix}.attn.norm_q.weight"), vec![hd]),
        (format!("{prefix}.attn.norm_k.weight"), vec![hd]),
        (format!("{prefix}.attn.to_out.0.weight"), vec![d, w]),
        (format!("{prefix}.norm2.weight"), vec![d]),
        (format!("{prefix}.ff.net.0.proj.weight"), vec![2 * f, d]),
        (format!("{prefix}.ff.net.2.weight"), vec![d, f]),
    ]
}

pub(crate) fn h3_lora_tensor_specs(
    spec: &H3Spec,
    prefix: &str,
    rank: usize,
) -> [(String, Vec<usize>); 12] {
    let d = spec.hidden;
    let w = spec.heads * spec.head_dim;
    let f = spec.ffn;
    [
        (
            format!("{prefix}.attn.to_q.lora_A.default.weight"),
            vec![rank, d],
        ),
        (
            format!("{prefix}.attn.to_q.lora_B.default.weight"),
            vec![w, rank],
        ),
        (
            format!("{prefix}.attn.to_k.lora_A.default.weight"),
            vec![rank, d],
        ),
        (
            format!("{prefix}.attn.to_k.lora_B.default.weight"),
            vec![w, rank],
        ),
        (
            format!("{prefix}.attn.to_v.lora_A.default.weight"),
            vec![rank, d],
        ),
        (
            format!("{prefix}.attn.to_v.lora_B.default.weight"),
            vec![w, rank],
        ),
        (
            format!("{prefix}.attn.to_out.0.lora_A.default.weight"),
            vec![rank, w],
        ),
        (
            format!("{prefix}.attn.to_out.0.lora_B.default.weight"),
            vec![d, rank],
        ),
        (
            format!("{prefix}.ff.net.0.proj.lora_A.default.weight"),
            vec![rank, d],
        ),
        (
            format!("{prefix}.ff.net.0.proj.lora_B.default.weight"),
            vec![2 * f, rank],
        ),
        (
            format!("{prefix}.ff.net.2.lora_A.default.weight"),
            vec![rank, f],
        ),
        (
            format!("{prefix}.ff.net.2.lora_B.default.weight"),
            vec![d, rank],
        ),
    ]
}

/// Derives active BF16 bytes of one MiniMax-H3 transformer block (plus optional online LoRA) from `spec`.
pub(crate) fn active_h3_block_bytes_from_spec(spec: &H3Spec, lora_rank: usize) -> u64 {
    let base: u64 = h3_block_tensor_specs(spec, "b")
        .iter()
        .map(|(_, shape)| shape.iter().product::<usize>() as u64 * 2)
        .sum();
    let lora: u64 = if lora_rank > 0 {
        h3_lora_tensor_specs(spec, "b", lora_rank)
            .iter()
            .map(|(_, shape)| shape.iter().product::<usize>() as u64 * 2)
            .sum()
    } else {
        0
    };
    base + lora
}

/// Derives active BF16 bytes of `prefix` directly from safetensors headers and verifies consistency with `spec`.
pub(crate) fn active_h3_block_bytes_from_ckpt(
    base_ckpt: &MappedCheckpoint,
    lora_ckpt: Option<&MappedCheckpoint>,
    spec: &H3Spec,
    lora_rank: usize,
    prefix: &str,
) -> Result<u64> {
    let mut total = 0u64;
    for (name, shape) in h3_block_tensor_specs(spec, prefix) {
        let view = base_ckpt.tensor(&name)?;
        ensure!(
            view.dtype() == Dtype::BF16 && view.shape() == shape.as_slice(),
            "tensor {name} header {:?}/{:?} != BF16/{shape:?}",
            view.dtype(),
            view.shape()
        );
        total = total
            .checked_add(view.data().len() as u64)
            .context("block byte sum overflow")?;
    }
    if lora_rank > 0 {
        let lckpt = lora_ckpt.context("lora_rank > 0 requires LoRA checkpoint")?;
        for (name, shape) in h3_lora_tensor_specs(spec, prefix, lora_rank) {
            let view = lckpt.tensor(&name)?;
            ensure!(
                view.dtype() == Dtype::BF16 && view.shape() == shape.as_slice(),
                "tensor {name} header {:?}/{:?} != BF16/{shape:?}",
                view.dtype(),
                view.shape()
            );
            total = total
                .checked_add(view.data().len() as u64)
                .context("LoRA block byte sum overflow")?;
        }
    }
    let expected = active_h3_block_bytes_from_spec(spec, lora_rank);
    ensure!(
        total == expected,
        "header-derived block bytes {total} != spec-derived {expected} for {prefix}"
    );
    Ok(total)
}

fn dit_block_tensor_specs(spec: &ImageSpec, prefix: &str) -> [(String, Vec<usize>); 10] {
    h3_block_tensor_specs(&spec.to_h3_spec(), prefix)
}

pub(crate) fn prefetch_dit_block_mmap(ckpt: &MappedCheckpoint, spec: &ImageSpec, prefix: &str) {
    for (name, _) in dit_block_tensor_specs(spec, prefix) {
        if let Ok(view) = ckpt.tensor(&name) {
            prefetch_mmap_slice(view.data());
        }
    }
}

/// Validates one BF16 tensor in parallel on mmap and uploads asynchronously, waiting only for host release.
pub(crate) fn stage_bf16_tensor_from_mmap(
    dev: &TpuDevice,
    ckpt: &MappedCheckpoint,
    name: &str,
    expected_shape: &[usize],
    target_memory: Option<&MemoryKindInfo>,
    unaligned: &mut Vec<String>,
) -> Result<TpuBuffer> {
    let view = ckpt.tensor(name)?;
    // Declared before `done_ev` so any `AlignedCopy` scratch drops after PJRT finishes reading it.
    let validated = validate_bf16_view_parallel(&view, name, expected_shape)?;
    if validated.is_aligned_copy() {
        unaligned.push(name.to_string());
    }
    let dims: Vec<i64> = expected_shape.iter().map(|&v| v as i64).collect();
    let sem = HostSemantics::ImmutableUntilTransferCompletes;
    // SAFETY: `done_ev` is awaited (and awaits on drop if error) before `validated` drops.
    let (buf, done_ev) =
        unsafe { dev.upload_bf16_bytes_async(validated.as_bytes(), &dims, sem, target_memory)? };
    done_ev
        .wait()
        .with_context(|| format!("await {name} host buffer release"))?;
    drop(validated);
    Ok(buf)
}

/// Validates the 10 BF16 tensors of a DiT or refiner block in parallel on mmap and uploads asynchronously in one batch.
pub(crate) fn stage_dit_block_from_mmap(
    dev: &TpuDevice,
    ckpt: &MappedCheckpoint,
    spec: &ImageSpec,
    prefix: &str,
    target_memory: Option<&MemoryKindInfo>,
    unaligned: &mut Vec<String>,
) -> Result<[TpuBuffer; 10]> {
    let specs = dit_block_tensor_specs(spec, prefix);
    // Declared before `done_events` so any `AlignedCopy` scratch drops after PJRT finishes reading it.
    let mut validated: Vec<(ValidatedBf16Bytes<'_>, Vec<i64>)> = Vec::with_capacity(specs.len());
    for (name, shape) in &specs {
        let view = ckpt.tensor(name)?;
        let bytes = validate_bf16_view_parallel(&view, name, shape)?;
        if bytes.is_aligned_copy() {
            unaligned.push(name.clone());
        }
        let dims: Vec<i64> = shape.iter().map(|&v| v as i64).collect();
        validated.push((bytes, dims));
    }
    let sem = HostSemantics::ImmutableUntilTransferCompletes;
    let mut bufs = Vec::with_capacity(validated.len());
    let mut done_events: Vec<TpuEvent> = Vec::with_capacity(validated.len());
    for (bytes, dims) in &validated {
        // SAFETY: `done_events` is awaited (and awaits on drop if error) so `bytes` outlives the transfer.
        let (buf, ev) =
            unsafe { dev.upload_bf16_bytes_async(bytes.as_bytes(), dims, sem, target_memory)? };
        bufs.push(buf);
        done_events.push(ev);
    }
    for ev in done_events {
        ev.wait()
            .with_context(|| format!("await {prefix} host buffer release"))?;
    }
    drop(validated);
    bufs.try_into()
        .map_err(|_| anyhow::anyhow!("block weight buffer count != 10 for {prefix}"))
}

pub(super) fn upload_block_weights(
    dev: &TpuDevice,
    spec: &ImageSpec,
    weights: &HostDitBlockWeights,
    target_memory: Option<&MemoryKindInfo>,
) -> Result<[TpuBuffer; 10]> {
    let d = spec.hidden as i64;
    let w = (spec.heads * spec.head_dim) as i64;
    let hd = spec.head_dim as i64;
    let f = spec.ffn as i64;
    let f2 = (2 * spec.ffn) as i64;
    let sem = HostSemantics::ImmutableOnlyDuringCall;
    Ok([
        dev.upload_bf16_to_memory(&weights.norm1, &[d], sem, target_memory)?,
        dev.upload_bf16_to_memory(&weights.to_q, &[w, d], sem, target_memory)?,
        dev.upload_bf16_to_memory(&weights.to_k, &[w, d], sem, target_memory)?,
        dev.upload_bf16_to_memory(&weights.to_v, &[w, d], sem, target_memory)?,
        dev.upload_bf16_to_memory(&weights.norm_q, &[hd], sem, target_memory)?,
        dev.upload_bf16_to_memory(&weights.norm_k, &[hd], sem, target_memory)?,
        dev.upload_bf16_to_memory(&weights.to_out, &[d, w], sem, target_memory)?,
        dev.upload_bf16_to_memory(&weights.norm2, &[d], sem, target_memory)?,
        dev.upload_bf16_to_memory(&weights.ff_up, &[f2, d], sem, target_memory)?,
        dev.upload_bf16_to_memory(&weights.ff_down, &[d, f], sem, target_memory)?,
    ])
}

/// Loads `time_embedder.linear_{1,2}.{weight,bias}` (F32) for an [`H3Spec`] from a multi-shard checkpoint.
pub(crate) fn load_time_embedder_h3(
    ckpt: &MappedCheckpoint,
    spec: &H3Spec,
) -> Result<AdalnTimeEmbedder> {
    Ok(AdalnTimeEmbedder {
        linear_1_weight: read_f32_ckpt(
            ckpt,
            "time_embedder.linear_1.weight",
            &[spec.time_hidden, spec.freq_dim],
        )?,
        linear_1_bias: read_f32_ckpt(ckpt, "time_embedder.linear_1.bias", &[spec.time_hidden])?,
        linear_2_weight: read_f32_ckpt(
            ckpt,
            "time_embedder.linear_2.weight",
            &[spec.time_dim, spec.time_hidden],
        )?,
        linear_2_bias: read_f32_ckpt(ckpt, "time_embedder.linear_2.bias", &[spec.time_dim])?,
    })
}

pub(super) fn load_block_active_weights(
    ckpt: &MappedCheckpoint,
    spec: &ImageSpec,
    layer: usize,
) -> Result<HostDitBlockWeights> {
    let d = spec.hidden;
    let w = spec.heads * spec.head_dim;
    let hd = spec.head_dim;
    let f = spec.ffn;
    let p = format!("transformer_blocks.{layer}");
    Ok(HostDitBlockWeights {
        norm1: read_bf16_ckpt(ckpt, &format!("{p}.norm1.weight"), &[d])?,
        to_q: read_bf16_ckpt(ckpt, &format!("{p}.attn.to_q.weight"), &[w, d])?,
        to_k: read_bf16_ckpt(ckpt, &format!("{p}.attn.to_k.weight"), &[w, d])?,
        to_v: read_bf16_ckpt(ckpt, &format!("{p}.attn.to_v.weight"), &[w, d])?,
        norm_q: read_bf16_ckpt(ckpt, &format!("{p}.attn.norm_q.weight"), &[hd])?,
        norm_k: read_bf16_ckpt(ckpt, &format!("{p}.attn.norm_k.weight"), &[hd])?,
        to_out: read_bf16_ckpt(ckpt, &format!("{p}.attn.to_out.0.weight"), &[d, w])?,
        norm2: read_bf16_ckpt(ckpt, &format!("{p}.norm2.weight"), &[d])?,
        ff_up: read_bf16_ckpt(ckpt, &format!("{p}.ff.net.0.proj.weight"), &[2 * f, d])?,
        ff_down: read_bf16_ckpt(ckpt, &format!("{p}.ff.net.2.weight"), &[d, f])?,
    })
}

/// Loads `time_embedder.linear_{1,2}.{weight,bias}` (F32) read-only from a safetensors shard.
pub fn load_time_embedder_from_shard(
    shard_path: &Path,
    spec: &ImageSpec,
) -> Result<AdalnTimeEmbedder> {
    let file = File::open(shard_path).with_context(|| format!("open {}", shard_path.display()))?;
    // SAFETY: read-only memory map of an immutable checkpoint shard.
    let mmap = unsafe { MmapOptions::new().map(&file) }
        .with_context(|| format!("mmap {}", shard_path.display()))?;
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("parse safetensors {}", shard_path.display()))?;
    Ok(AdalnTimeEmbedder {
        linear_1_weight: read_f32_tensor(
            &st,
            "time_embedder.linear_1.weight",
            &[spec.time_hidden, spec.freq_dim],
        )?,
        linear_1_bias: read_f32_tensor(&st, "time_embedder.linear_1.bias", &[spec.time_hidden])?,
        linear_2_weight: read_f32_tensor(
            &st,
            "time_embedder.linear_2.weight",
            &[spec.time_dim, spec.time_hidden],
        )?,
        linear_2_bias: read_f32_tensor(&st, "time_embedder.linear_2.bias", &[spec.time_dim])?,
    })
}

/// Loads `transformer_blocks.{layer}.adaln_proj.linear.{weight,bias}` (BF16) read-only from a shard.
pub fn load_block_adaln_proj_from_shard(
    shard_path: &Path,
    spec: &ImageSpec,
    layer: usize,
) -> Result<BlockAdalnProjWeights> {
    let file = File::open(shard_path).with_context(|| format!("open {}", shard_path.display()))?;
    // SAFETY: read-only memory map of an immutable checkpoint shard.
    let mmap = unsafe { MmapOptions::new().map(&file) }
        .with_context(|| format!("mmap {}", shard_path.display()))?;
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("parse safetensors {}", shard_path.display()))?;
    let out_dim = 6 * spec.hidden * MODALITIES as usize;
    let prefix = format!("transformer_blocks.{layer}.adaln_proj.linear");
    Ok(BlockAdalnProjWeights {
        weight: read_bf16_tensor(&st, &format!("{prefix}.weight"), &[out_dim, spec.time_dim])?,
        bias: read_bf16_tensor(&st, &format!("{prefix}.bias"), &[out_dim])?,
    })
}

/// Loads the 10 active BF16 tensors of `transformer_blocks.{layer}` read-only from a safetensors shard.
pub fn load_block_active_weights_from_shard(
    shard_path: &Path,
    spec: &ImageSpec,
    layer: usize,
) -> Result<HostDitBlockWeights> {
    let file = File::open(shard_path).with_context(|| format!("open {}", shard_path.display()))?;
    // SAFETY: read-only memory map of an immutable checkpoint shard.
    let mmap = unsafe { MmapOptions::new().map(&file) }
        .with_context(|| format!("mmap {}", shard_path.display()))?;
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("parse safetensors {}", shard_path.display()))?;
    let d = spec.hidden;
    let w = spec.heads * spec.head_dim;
    let hd = spec.head_dim;
    let f = spec.ffn;
    let p = format!("transformer_blocks.{layer}");
    Ok(HostDitBlockWeights {
        norm1: read_bf16_tensor(&st, &format!("{p}.norm1.weight"), &[d])?,
        to_q: read_bf16_tensor(&st, &format!("{p}.attn.to_q.weight"), &[w, d])?,
        to_k: read_bf16_tensor(&st, &format!("{p}.attn.to_k.weight"), &[w, d])?,
        to_v: read_bf16_tensor(&st, &format!("{p}.attn.to_v.weight"), &[w, d])?,
        norm_q: read_bf16_tensor(&st, &format!("{p}.attn.norm_q.weight"), &[hd])?,
        norm_k: read_bf16_tensor(&st, &format!("{p}.attn.norm_k.weight"), &[hd])?,
        to_out: read_bf16_tensor(&st, &format!("{p}.attn.to_out.0.weight"), &[d, w])?,
        norm2: read_bf16_tensor(&st, &format!("{p}.norm2.weight"), &[d])?,
        ff_up: read_bf16_tensor(&st, &format!("{p}.ff.net.0.proj.weight"), &[2 * f, d])?,
        ff_down: read_bf16_tensor(&st, &format!("{p}.ff.net.2.weight"), &[d, f])?,
    })
}

pub(crate) fn read_bf16_ckpt(
    ckpt: &MappedCheckpoint,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<bf16>> {
    let view = ckpt.tensor(name)?;
    read_bf16_view(&view, name, expected_shape)
}

pub(crate) fn read_f32_ckpt(
    ckpt: &MappedCheckpoint,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>> {
    let view = ckpt.tensor(name)?;
    read_f32_view(&view, name, expected_shape)
}

fn read_bf16_tensor(
    st: &SafeTensors<'_>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<bf16>> {
    let view = st
        .tensor(name)
        .with_context(|| format!("missing tensor {name}"))?;
    read_bf16_view(&view, name, expected_shape)
}

pub(super) const PARALLEL_FINITE_MIN_BYTES: usize = 1024 * 1024;

/// Validated BF16 tensor bytes ready for PJRT upload: zero-copy mmap borrow when 2-byte aligned,
/// or a 2-byte-aligned scratch copy when the shard byte offset is odd.
pub(crate) enum ValidatedBf16Bytes<'a> {
    Borrowed(&'a [u8]),
    AlignedCopy(Vec<bf16>),
}

impl ValidatedBf16Bytes<'_> {
    pub(crate) fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Borrowed(bytes) => bytes,
            Self::AlignedCopy(vals) => unsafe {
                std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), vals.len() * 2)
            },
        }
    }

    pub(crate) fn is_aligned_copy(&self) -> bool {
        matches!(self, Self::AlignedCopy(_))
    }
}

/// Advises the kernel to prefetch an mmap byte range asynchronously (`MADV_WILLNEED`).
pub(crate) fn prefetch_mmap_slice(bytes: &[u8]) {
    #[cfg(unix)]
    if !bytes.is_empty() {
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let page_size = usize::try_from(page)
            .ok()
            .filter(|&p| p.is_power_of_two())
            .expect("sysconf(_SC_PAGESIZE) returned invalid page size");
        let addr = bytes.as_ptr() as usize;
        let aligned_addr = addr & !(page_size - 1);
        let aligned_len = (addr - aligned_addr).saturating_add(bytes.len());
        unsafe {
            let _ = libc::madvise(
                aligned_addr as *mut libc::c_void,
                aligned_len,
                libc::MADV_WILLNEED,
            );
        }
    }
}

pub(in crate::backend::tpu) fn join_bool_workers(
    handles: Vec<std::thread::ScopedJoinHandle<'_, bool>>,
    context: &str,
) -> Result<bool> {
    let mut all_ok = true;
    let mut panicked = false;
    for handle in handles {
        match handle.join() {
            Ok(ok) => all_ok &= ok,
            Err(_) => panicked = true,
        }
    }
    ensure!(!panicked, "{context} worker thread panicked");
    Ok(all_ok)
}

pub(super) fn check_bf16_bytes_finite(data: &[u8]) -> Result<bool> {
    let check_chunk = |slice: &[u8]| -> bool {
        slice
            .as_chunks::<2>()
            .0
            .iter()
            .all(|&pair| (u16::from_le_bytes(pair) & 0x7f80) != 0x7f80)
    };
    if data.len() < PARALLEL_FINITE_MIN_BYTES {
        return Ok(check_chunk(data));
    }
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(32);
    if workers <= 1 {
        return Ok(check_chunk(data));
    }
    let elems = data.len() / 2;
    let elems_per_chunk = elems.div_ceil(workers);
    let bytes_per_chunk = elems_per_chunk * 2;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for chunk in data.chunks(bytes_per_chunk) {
            handles.push(scope.spawn(move || check_chunk(chunk)));
        }
        join_bool_workers(handles, "BF16 finiteness")
    })
}

/// Validates BF16 finiteness directly on raw bytes without copying when 2-byte aligned.
pub(crate) fn validate_bf16_bytes_parallel<'a>(
    data: &'a [u8],
    name: &str,
) -> Result<ValidatedBf16Bytes<'a>> {
    ensure!(
        data.len().is_multiple_of(2),
        "tensor {name} byte len {} is odd",
        data.len()
    );
    ensure!(
        check_bf16_bytes_finite(data)?,
        "tensor {name} contains non-finite value"
    );
    if (data.as_ptr() as usize).is_multiple_of(std::mem::align_of::<bf16>()) {
        Ok(ValidatedBf16Bytes::Borrowed(data))
    } else {
        let vals: Vec<bf16> = data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| bf16::from_le_bytes(pair))
            .collect();
        Ok(ValidatedBf16Bytes::AlignedCopy(vals))
    }
}

/// Validates BF16 dtype, shape, and finiteness directly on `view` without copying when 2-byte aligned.
pub(crate) fn validate_bf16_view_parallel<'a>(
    view: &TensorView<'a>,
    name: &str,
    expected_shape: &[usize],
) -> Result<ValidatedBf16Bytes<'a>> {
    ensure!(
        view.dtype() == Dtype::BF16,
        "tensor {name} dtype {:?} != BF16",
        view.dtype()
    );
    ensure!(
        view.shape() == expected_shape,
        "tensor {name} shape {:?} != {expected_shape:?}",
        view.shape()
    );
    validate_bf16_bytes_parallel(view.data(), name)
}

fn read_bf16_view(
    view: &TensorView<'_>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<bf16>> {
    ensure!(
        view.dtype() == Dtype::BF16,
        "tensor {name} dtype {:?} != BF16",
        view.dtype()
    );
    ensure!(
        view.shape() == expected_shape,
        "tensor {name} shape {:?} != {expected_shape:?}",
        view.shape()
    );
    let data = view.data();
    ensure!(
        data.len().is_multiple_of(2),
        "tensor {name} byte len {} is odd",
        data.len()
    );
    let mut out = Vec::with_capacity(data.len() / 2);
    for &chunk in data.as_chunks::<2>().0 {
        let v = bf16::from_le_bytes(chunk);
        ensure!(v.is_finite(), "tensor {name} contains non-finite value");
        out.push(v);
    }
    Ok(out)
}

fn read_f32_tensor(st: &SafeTensors<'_>, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
    let view = st
        .tensor(name)
        .with_context(|| format!("missing tensor {name}"))?;
    read_f32_view(&view, name, expected_shape)
}

fn read_f32_view(view: &TensorView<'_>, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
    ensure!(
        view.dtype() == Dtype::F32,
        "tensor {name} dtype {:?} != F32",
        view.dtype()
    );
    ensure!(
        view.shape() == expected_shape,
        "tensor {name} shape {:?} != {expected_shape:?}",
        view.shape()
    );
    let data = view.data();
    ensure!(
        data.len().is_multiple_of(4),
        "tensor {name} byte len {} not divisible by 4",
        data.len()
    );
    let mut out = Vec::with_capacity(data.len() / 4);
    for &chunk in data.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(chunk);
        ensure!(v.is_finite(), "tensor {name} contains non-finite value");
        out.push(v);
    }
    Ok(out)
}
