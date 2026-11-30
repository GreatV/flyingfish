//! MiniMax-H3 FL2VA transformer execution, and the MiniMax-H3-Image transformer.
use crate::backend::cuda::weights::{
    DequantCopy, QuantKernels, dequantizes, device_slot_bytes, quant_source_finite,
};
use crate::backend::cuda::{
    Device,
    blas::Blas,
    closure::Closure,
    contracts::{Tensor, TensorMut, view},
    cubin,
    flash::Flash,
    linear::LinearBiasMode,
    ops::{self, flat},
    verification::Shape,
};
use crate::backend::gpu::{
    CudaFunction, CudaModule, CudaSlice, CudaStream, CudaViewMut, DevicePtr, DevicePtrMut,
    LaunchConfig, PushKernelArg,
};
use crate::checkpoint::{MappedCheckpoint, TensorEntry, TensorManifest};
use crate::convrot::{ProductKernel, RotatePlan};
use crate::experts::disk::{AlignedBytes, SpanReader};
use crate::gguf::GgmlType;
use crate::minimax_h3::{
    AdalnPlan, AdalnTimeEmbedder, H3Spec, ImageLayout, ImageSchedule, ImageSpec, LinearStorage,
    MODALITIES, adaln_input, image_row_plan, mixed_adaln_input, rotary_rows,
};
use crate::prefill::READER_COUNTS;
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use safetensors::Dtype;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    rc::Rc,
    sync::{Arc, OnceLock},
};

#[path = "engine_minimax_h3_audio.rs"]
mod audio;
#[path = "engine_minimax_h3_pipeline.rs"]
mod pipeline;
#[cfg(feature = "cuda")]
pub use pipeline::VideoSession;
pub use pipeline::{ImageSession, image_latents};
#[path = "engine_minimax_h3_vae.rs"]
mod vae;

pub(super) fn open_blas(
    device: &Device,
    ops: &ops::Ops,
    runtime: &Path,
    closure: Rc<Closure>,
) -> Result<Blas> {
    #[cfg(feature = "cuda")]
    {
        Blas::new(device, ops, runtime, closure)
    }
    #[cfg(feature = "rocm")]
    {
        let _ = (ops, runtime, closure);
        Blas::new(Arc::clone(&device.stream))
    }
}

fn upload_runtime_half(
    stream: &Arc<CudaStream>,
    fp16: bool,
    name: &str,
    table: &[bf16],
) -> Result<CudaSlice<bf16>> {
    let mut converted = Vec::new();
    let bits = if fp16 {
        converted.extend_from_slice(table);
        crate::tensors::bf16_table_to_runtime_half(name, &mut converted)?;
        converted.as_slice()
    } else {
        table
    };
    stream
        .clone_htod(bits)
        .with_context(|| format!("upload {name}"))
}

fn equal_int8_bf16_rate(arch: &crate::backend::setup::DeviceArchitecture) -> bool {
    matches!(
        arch,
        crate::backend::setup::DeviceArchitecture::Hip(name) if name.starts_with("gfx11")
    )
}

fn bf16_preferred_for_device(
    arch: &crate::backend::setup::DeviceArchitecture,
    spec: &H3Spec,
    geometry: &crate::minimax_h3::Geometry,
    free_bytes: u64,
    weight_bytes: u64,
) -> Result<bool> {
    if !equal_int8_bf16_rate(arch) {
        return Ok(false);
    }
    let activation_bytes = crate::minimax_h3::unchunked_activation_bytes(spec, geometry)?;
    let sum = weight_bytes
        .checked_add(activation_bytes)
        .context("placement byte sum")?;
    Ok(sum <= free_bytes)
}

/// Selects `fl2va_bf16` over `fl2va_int8_convrot` when detected hardware has equal BF16/INT8 tensor-core rate
/// and the BF16 checkpoint plus activations fit in device memory.
pub(crate) fn prefer_hyperflow_bf16(
    ordinal: usize,
    spec: &H3Spec,
    component: &Path,
    geometry: &crate::minimax_h3::Geometry,
) -> Result<bool> {
    let device = Device::new(ordinal)?;
    if !equal_int8_bf16_rate(&device.info.arch) {
        return Ok(false);
    }
    let manifest = MappedCheckpoint::open_component(component, "diffusion_pytorch_model")?
        .minimax_h3_manifest(spec)?;
    let (free, _total) = device.ctx.mem_get_info()?;
    bf16_preferred_for_device(
        &device.info.arch,
        spec,
        geometry,
        u64::try_from(free)?,
        u64::try_from(manifest.resident_bytes)?,
    )
}

#[cfg(test)]
pub(super) fn capture_graph(
    stream: &Arc<CudaStream>,
    auto_free: bool,
    launch: impl FnOnce() -> Result<()>,
) -> Result<crate::backend::gpu::CudaGraph> {
    #[cfg(feature = "cuda")]
    {
        use cudarc::driver::sys::{CUgraphInstantiate_flags as F, CUstreamCaptureMode as M};
        stream.begin_capture(M::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let launched = launch();
        let flags = if auto_free {
            F::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH
        } else {
            F(0)
        };
        let captured = stream.end_capture(flags);
        launched?;
        captured?.context("stream capture produced no graph")
    }
    #[cfg(feature = "rocm")]
    {
        let _ = auto_free;
        let capture = stream.begin_capture()?;
        let launched = launch();
        let captured = capture.finish();
        launched?;
        captured
    }
}

/// Decode normalized F32 NCHW image latents to F32 RGB HWC before clamp and quantization.
pub fn image_decode(
    model: &Path,
    (ordinal, runtime): (usize, &Path),
    extent: [usize; 2],
    normalized: &[f32],
) -> Result<Vec<f32>> {
    ensure!(
        normalized.iter().all(|v| v.is_finite()),
        "image VAE input is nonfinite"
    );
    let device = Device::new(ordinal)?;
    let ops = ops::Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let mut blas = open_blas(
        &device,
        &ops,
        runtime,
        Rc::new(Closure::new(true, "image VAE".into())),
    )?;
    let input = device.stream.clone_htod(normalized)?;
    let rgb = vae::decode_image_device(&device, &mut blas, model, &input, extent)?;
    let output = device.stream.clone_dtoh(&rgb)?;
    ensure!(
        output.iter().all(|v| v.is_finite()),
        "image VAE output is nonfinite"
    );
    Ok(output)
}

/// F32 RGB HWC in [0,255] and caller posterior noise to normalized F32 NCHW latents and their spatial extent.
pub fn image_encode(
    model: &Path,
    (ordinal, runtime): (usize, &Path),
    extent: [usize; 2],
    rgb: &[f32],
    epsilon: &[f32],
) -> Result<(Vec<f32>, [usize; 2])> {
    ensure!(
        rgb.iter()
            .all(|v| v.is_finite() && (0.0..=255.0).contains(v)),
        "image VAE RGB outside [0,255]"
    );
    ensure!(
        epsilon.iter().all(|v| v.is_finite()),
        "image VAE posterior noise is nonfinite"
    );
    let device = Device::new(ordinal)?;
    let ops = ops::Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let blas = open_blas(
        &device,
        &ops,
        runtime,
        Rc::new(Closure::new(true, "image VAE encoder".into())),
    )?;
    let pixels = device.stream.clone_htod(rgb)?;
    let noise = device.stream.clone_htod(epsilon)?;
    let (latents, shape) =
        vae::encode_image_device(&device, &blas, model, &pixels, extent, &noise)?;
    let output = device.stream.clone_dtoh(&latents)?;
    ensure!(
        output.iter().all(|v| v.is_finite()),
        "image VAE encoder output is nonfinite"
    );
    Ok((output, shape))
}

/// Direct-IO read granularity.
const READ_CHUNK_BYTES: u64 = 32 << 20;

/// Published element types a tensor upload accepts.
trait Element: crate::backend::gpu::DeviceRepr {
    const DTYPE: Dtype;
    fn finite(bytes: &[u8]) -> bool;
}

impl Element for bf16 {
    const DTYPE: Dtype = Dtype::BF16;
    fn finite(bytes: &[u8]) -> bool {
        width2_finite(bytes, 0x7f80)
    }
}

impl Element for f32 {
    const DTYPE: Dtype = Dtype::F32;
    fn finite(bytes: &[u8]) -> bool {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .all(|v| f32::from_le_bytes(*v).is_finite())
    }
}

impl Element for i8 {
    const DTYPE: Dtype = Dtype::I8;
    /// Every int8 code is finite.
    fn finite(_bytes: &[u8]) -> bool {
        true
    }
}

/// O_DIRECT reads of single manifest tensors through one aligned pageable staging buffer.
struct EntryReader {
    dir: PathBuf,
    readers: BTreeMap<String, SpanReader>,
    staging: Option<AlignedBytes>,
}

/// One batched direct-read destination: tensor identity plus a disjoint writable
/// window of the pinned arena at the tensor's packed offset, exactly its
/// `entry.bytes`; only the owning worker thread dereferences it.
struct DirectRead<'a> {
    name: &'a str,
    entry: &'a TensorEntry,
    dest: *mut u8,
    dest_len: usize,
    cast: FillCast,
}

fn align_min() -> usize {
    4096
}

/// The batch base pointer, Send by the disjoint-index discipline of `read_many_direct`.
struct DirectBatch(*mut u8);

impl Copy for DirectBatch {}
impl Clone for DirectBatch {
    fn clone(&self) -> Self {
        *self
    }
}
unsafe impl Send for DirectBatch {}
unsafe impl Sync for DirectBatch {}

/// One owned direct-read destination: a tensor identity plus a disjoint writable window of a
/// pinned arena. `Raw` fills `entry.bytes`; `F32ToBf16` fills half of it with the narrowed
/// values. Ownership lets the batch cross into a fill thread.
#[derive(Clone)]
pub(crate) struct OwnedRead {
    name: String,
    entry: TensorEntry,
    dest: *mut u8,
    dest_len: usize,
    cast: FillCast,
}

/// Destination form of one fill read: the stored bytes, their BF16 narrowing, or BF16
/// weight bits rewritten as FP16. F32, I8, and U8 stay [`FillCast::Raw`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FillCast {
    Raw,
    F32ToBf16,
    F32ToFp16,
    Bf16ToFp16,
}

fn weight_fill_cast(fp16: bool, entry: &TensorEntry) -> FillCast {
    if fp16 && entry.quant.is_none() && entry.dtype == Dtype::BF16 {
        FillCast::Bf16ToFp16
    } else {
        FillCast::Raw
    }
}

/// Element stored in the filled window. FP16 casts use exponent `0x7C00`; BF16 uses `0x7F80`.
fn fill_element_dtype(cast: FillCast, published: Dtype) -> Dtype {
    match cast {
        FillCast::Bf16ToFp16 | FillCast::F32ToFp16 => Dtype::F16,
        FillCast::F32ToBf16 => Dtype::BF16,
        FillCast::Raw => published,
    }
}

fn width2_finite(bytes: &[u8], exponent: u16) -> bool {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .all(|v| u16::from_le_bytes(*v) & exponent != exponent)
}

fn runtime_half_finite(bytes: &[u8], dtype: Dtype) -> bool {
    let exponent = match dtype {
        Dtype::F16 => 0x7c00,
        Dtype::BF16 => 0x7f80,
        _ => return false,
    };
    width2_finite(bytes, exponent)
}

/// The resident ring's raw windows keep the loader's finite check: unquantized F32, BF16, and
/// F16 kept in raw form are scanned before publication; every I8 code is finite.
pub(super) fn resident_raw_finite(
    name: &str,
    entry: &TensorEntry,
    cast: FillCast,
    window: &[u8],
) -> Result<()> {
    if cast == FillCast::Raw && entry.quant.is_none() {
        match entry.dtype {
            Dtype::F32 => ensure!(<f32 as Element>::finite(window), "{name}: nonfinite value"),
            Dtype::BF16 => ensure!(<bf16 as Element>::finite(window), "{name}: nonfinite value"),
            Dtype::F16 => ensure!(
                runtime_half_finite(window, Dtype::F16),
                "{name}: nonfinite value"
            ),
            Dtype::I8 => {}
            other => bail!("{name}: unsupported raw resident dtype {other:?}"),
        }
    }
    Ok(())
}

const MIN_RING_CHUNK_BYTES: usize = 4 << 20;
const RESIDENT_RING_HOST_RESERVE: usize = 4 << 30;

fn parse_dev_pair(text: &str, context: &str) -> Result<(u64, u64)> {
    let trimmed = text.trim();
    let (maj, min) = trimmed
        .split_once(':')
        .with_context(|| format!("{context}: invalid major:minor {trimmed:?}"))?;
    Ok((
        maj.parse::<u64>()
            .with_context(|| format!("{context}: invalid major {maj:?}"))?,
        min.parse::<u64>()
            .with_context(|| format!("{context}: invalid minor {min:?}"))?,
    ))
}

fn collect_leaf_drives(
    root: &Path,
    maj: u64,
    min: u64,
    visited: &mut std::collections::BTreeSet<(u64, u64)>,
    leaves: &mut std::collections::BTreeSet<(u64, u64)>,
) -> Result<()> {
    if !visited.insert((maj, min)) {
        return Ok(());
    }
    let node = root.join(format!("sys/dev/block/{maj}:{min}"));
    ensure!(node.exists(), "sysfs block node {} missing", node.display());
    let slaves_dir = node.join("slaves");
    let mut slaves = Vec::new();
    if slaves_dir.is_dir() {
        for entry in std::fs::read_dir(&slaves_dir)
            .with_context(|| format!("read {}", slaves_dir.display()))?
        {
            let entry = entry?;
            let dev_path = entry.path().join("dev");
            let text = std::fs::read_to_string(&dev_path)
                .with_context(|| format!("read {}", dev_path.display()))?;
            slaves.push(parse_dev_pair(&text, &dev_path.display().to_string())?);
        }
    }
    if !slaves.is_empty() {
        for (smaj, smin) in slaves {
            collect_leaf_drives(root, smaj, smin, visited, leaves)?;
        }
        return Ok(());
    }
    if node.join("partition").exists() {
        let canonical = std::fs::canonicalize(&node)
            .with_context(|| format!("canonicalize {}", node.display()))?;
        let parent = canonical
            .parent()
            .with_context(|| format!("partition {} lacks parent disk", canonical.display()))?;
        let dev_path = parent.join("dev");
        let text = std::fs::read_to_string(&dev_path)
            .with_context(|| format!("read {}", dev_path.display()))?;
        leaves.insert(parse_dev_pair(&text, &dev_path.display().to_string())?);
    } else {
        leaves.insert((maj, min));
    }
    Ok(())
}

fn overlay_backing_path(super_opts: &str) -> Option<&str> {
    for opt in super_opts.split(',') {
        if let Some(path) = opt.strip_prefix("upperdir=")
            && !path.is_empty()
        {
            return Some(path);
        }
    }
    for opt in super_opts.split(',') {
        if let Some(paths) = opt.strip_prefix("lowerdir=")
            && let Some(first) = paths.split(':').find(|p| !p.is_empty())
        {
            return Some(first);
        }
    }
    None
}

#[derive(Clone, Copy)]
struct PathStat {
    dev: u64,
    rdev: u64,
    is_block: bool,
}

fn stat_path(path: &Path) -> std::io::Result<PathStat> {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};
    let meta = std::fs::metadata(path)?;
    Ok(PathStat {
        dev: meta.dev(),
        rdev: meta.rdev(),
        is_block: meta.file_type().is_block_device(),
    })
}

fn btrfs_fsid_devices(root: &Path, target: (u64, u64)) -> Result<Option<Vec<(u64, u64)>>> {
    let btrfs_root = root.join("sys/fs/btrfs");
    let entries = match std::fs::read_dir(&btrfs_root) {
        Ok(entries) => entries,
        Err(error) if error.raw_os_error() == Some(libc::ENOENT) => return Ok(None),
        Err(error) => return Err(error).with_context(|| format!("read {}", btrfs_root.display())),
    };
    for entry in entries {
        let entry = entry.with_context(|| format!("read {}", btrfs_root.display()))?;
        let fsid_path = entry.path();
        let ftype = entry
            .file_type()
            .with_context(|| format!("stat {}", fsid_path.display()))?;
        if !ftype.is_dir() && !ftype.is_symlink() {
            continue;
        }
        let devices_dir = fsid_path.join("devices");
        let dev_entries = match std::fs::read_dir(&devices_dir) {
            Ok(entries) => entries,
            Err(error) if error.raw_os_error() == Some(libc::ENOENT) => continue,
            Err(error) => {
                return Err(error).with_context(|| format!("read {}", devices_dir.display()));
            }
        };
        let mut devs = Vec::new();
        for dev_entry in dev_entries {
            let dev_entry = dev_entry.with_context(|| format!("read {}", devices_dir.display()))?;
            let dev_path = dev_entry.path().join("dev");
            let text = std::fs::read_to_string(&dev_path)
                .with_context(|| format!("read {}", dev_path.display()))?;
            devs.push(parse_dev_pair(&text, &dev_path.display().to_string())?);
        }
        if devs.contains(&target) {
            return Ok(Some(devs));
        }
    }
    Ok(None)
}

fn block_drive_count_for_dev_with(
    dev: u64,
    root: &Path,
    dir: &Path,
    stat_fn: &dyn Fn(&Path) -> std::io::Result<PathStat>,
) -> Result<(usize, String)> {
    let (maj, min) = (u64::from(libc::major(dev)), u64::from(libc::minor(dev)));
    if maj == 0 {
        let mountinfo_path = root.join("proc/self/mountinfo");
        let mountinfo = std::fs::read_to_string(&mountinfo_path)
            .with_context(|| format!("read {}", mountinfo_path.display()))?;
        let target = format!("0:{min}");
        let line = mountinfo
            .lines()
            .find(|line| line.split_whitespace().nth(2) == Some(target.as_str()))
            .with_context(|| {
                format!(
                    "mountinfo {} lacks device {target} for {}",
                    mountinfo_path.display(),
                    dir.display()
                )
            })?;
        let (_, tail) = line
            .split_once(" - ")
            .with_context(|| format!("mountinfo line missing separator: {line}"))?;
        let mut fields = tail.split_whitespace();
        let fstype = fields.next().context("mountinfo missing fstype")?;
        let source = fields.next().unwrap_or("");
        let super_opts = fields.next().unwrap_or("");
        let resolve_under_root = |path: &str| {
            if root == Path::new("/") {
                PathBuf::from(path)
            } else {
                root.join(path.trim_start_matches('/'))
            }
        };
        if fstype == "overlay" {
            let backing = overlay_backing_path(super_opts).with_context(|| {
                format!(
                    "overlay mount 0:{min} lacks upperdir/lowerdir for {}",
                    dir.display()
                )
            })?;
            let backing_path = resolve_under_root(backing);
            let backing_dev = match stat_fn(&backing_path) {
                Ok(st) => st.dev,
                Err(error) if error.raw_os_error() == Some(libc::ENOENT) => {
                    return Ok((1, "overlay_backing_unresolved".into()));
                }
                Err(error) => {
                    return Err(error).with_context(|| {
                        format!("stat overlay backing {}", backing_path.display())
                    });
                }
            };
            let bmaj = u64::from(libc::major(backing_dev));
            if bmaj == 0 {
                return Ok((1, "overlay_virtual_backing".into()));
            }
            return block_drive_count_for_dev_with(backing_dev, root, &backing_path, stat_fn);
        }
        if matches!(
            fstype,
            "tmpfs" | "ramfs" | "fuse" | "fuseblk" | "nfs" | "nfs4" | "9p" | "virtiofs"
        ) || fstype.starts_with("fuse.")
        {
            return Ok((1, "virtual_fs".into()));
        }
        let source_paths: Vec<&str> = source.split(':').collect();
        if !source.is_empty() && source_paths.iter().all(|p| p.starts_with('/')) {
            let mut visited = std::collections::BTreeSet::new();
            let mut leaves = std::collections::BTreeSet::new();
            let mut used_btrfs_sysfs = false;
            for src in source_paths {
                let src_path = resolve_under_root(src);
                let st = match stat_fn(&src_path) {
                    Ok(st) => st,
                    Err(error) if error.raw_os_error() == Some(libc::ENOENT) => continue,
                    Err(error) => {
                        return Err(error)
                            .with_context(|| format!("stat mount source {}", src_path.display()));
                    }
                };
                if !st.is_block {
                    continue;
                }
                let rpair = (
                    u64::from(libc::major(st.rdev)),
                    u64::from(libc::minor(st.rdev)),
                );
                if fstype == "btrfs"
                    && let Some(devs) = btrfs_fsid_devices(root, rpair)?
                {
                    used_btrfs_sysfs = true;
                    for (dmaj, dmin) in devs {
                        collect_leaf_drives(root, dmaj, dmin, &mut visited, &mut leaves)?;
                    }
                    continue;
                }
                collect_leaf_drives(root, rpair.0, rpair.1, &mut visited, &mut leaves)?;
            }
            if !leaves.is_empty() {
                let reason = if used_btrfs_sysfs {
                    "btrfs_devices"
                } else {
                    "mount_source"
                };
                return Ok((leaves.len(), reason.into()));
            }
        }
        return Ok((1, format!("unresolved_fs:{fstype}")));
    }
    let mut visited = std::collections::BTreeSet::new();
    let mut leaves = std::collections::BTreeSet::new();
    collect_leaf_drives(root, maj, min, &mut visited, &mut leaves)?;
    ensure!(
        !leaves.is_empty(),
        "no physical drives resolved for {maj}:{min} ({})",
        dir.display()
    );
    Ok((leaves.len(), "sysfs_block".into()))
}

fn block_drive_count_for_dev(dev: u64, root: &Path, dir: &Path) -> Result<(usize, String)> {
    block_drive_count_for_dev_with(dev, root, dir, &stat_path)
}

fn block_drive_count(dir: &Path) -> Result<(usize, String)> {
    use std::os::unix::fs::MetadataExt;
    let dev = std::fs::metadata(dir)
        .with_context(|| format!("stat {}", dir.display()))?
        .dev();
    block_drive_count_for_dev(dev, Path::new("/"), dir)
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ResidentRingSpec {
    pub(super) src_bytes: usize,
    pub(super) cast: FillCast,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ResidentRingPlan {
    pub(super) ring: bool,
    pub(super) drives: usize,
    pub(super) shards: usize,
    pub(super) tensors: usize,
    pub(super) chunks: usize,
    pub(super) in_flight: usize,
    pub(super) chunk_bytes: usize,
    pub(super) slot_bytes: usize,
    pub(super) ring_bytes: usize,
    pub(super) bounce_bound_bytes: usize,
    pub(super) host_available_bytes: usize,
    pub(super) host_reserve_bytes: usize,
}

fn dest_bytes_for_src_chunk(cast: FillCast, src_len: usize) -> Result<usize> {
    match cast {
        FillCast::Raw | FillCast::Bf16ToFp16 => Ok(src_len),
        FillCast::F32ToBf16 | FillCast::F32ToFp16 => {
            ensure!(
                src_len.is_multiple_of(4),
                "narrowing chunk length {src_len} is not a multiple of 4"
            );
            Ok(src_len / 2)
        }
    }
}

fn ring_chunk_candidates(max_src: usize) -> Vec<usize> {
    let cap = (READ_CHUNK_BYTES as usize).min(max_src);
    let cap = if cap >= 4 {
        cap - (cap % 4)
    } else {
        cap.max(1)
    };
    let floor = MIN_RING_CHUNK_BYTES.min(cap);
    let floor = if floor >= 4 {
        floor - (floor % 4)
    } else {
        floor.max(1)
    };
    let mut out = Vec::new();
    let mut current = cap;
    loop {
        if out.last().copied() != Some(current) {
            out.push(current);
        }
        if current <= floor {
            break;
        }
        let next = (current / 2).max(floor);
        current = if next >= 4 { next - (next % 4) } else { next };
    }
    out
}

fn ring_geometry(
    specs: &[ResidentRingSpec],
    chunk_bytes: usize,
    alignment: usize,
) -> Result<(usize, usize, usize)> {
    let mut chunks = 0usize;
    let mut slot_bytes = 0usize;
    let mut max_src_chunk = 0usize;
    for spec in specs {
        let step = chunk_bytes.min(spec.src_bytes.max(1));
        chunks = chunks
            .checked_add(spec.src_bytes.div_ceil(step))
            .context("resident ring chunk count overflow")?;
        let chunk_src = spec.src_bytes.min(chunk_bytes);
        max_src_chunk = max_src_chunk.max(chunk_src);
        let chunk_dst = dest_bytes_for_src_chunk(spec.cast, chunk_src)?;
        slot_bytes = slot_bytes.max(chunk_dst);
    }
    let bounce_per_worker = max_src_chunk
        .checked_add(alignment - 1)
        .map(|v| v & !(alignment - 1))
        .and_then(|v| v.checked_add(alignment))
        .context("resident ring bounce bound overflow")?;
    Ok((chunks, slot_bytes, bounce_per_worker))
}

fn derive_resident_ring(
    specs: &[ResidentRingSpec],
    (drives, shards): (usize, usize),
    (host_available_bytes, host_reserve_bytes): (usize, usize),
    alignment: usize,
) -> Result<ResidentRingPlan> {
    ensure!(
        drives > 0 && alignment > 0 && alignment.is_power_of_two(),
        "invalid resident ring drives={drives} alignment={alignment}"
    );
    let serial = ResidentRingPlan {
        ring: false,
        drives,
        shards,
        tensors: specs.len(),
        chunks: specs.len(),
        in_flight: 1,
        chunk_bytes: 0,
        slot_bytes: 0,
        ring_bytes: 0,
        bounce_bound_bytes: 0,
        host_available_bytes,
        host_reserve_bytes,
    };
    let max_src = specs.iter().map(|s| s.src_bytes).max().unwrap_or(0);
    if specs.is_empty() || max_src == 0 {
        return Ok(serial);
    }
    let headroom = host_available_bytes.saturating_sub(host_reserve_bytes);
    let preferred_budget = headroom / 4;
    let target_workers = (2 * drives).clamp(4, 8);
    let candidates = ring_chunk_candidates(max_src);
    let fits =
        |workers: usize, chunk_bytes: usize, budget: usize| -> Result<Option<ResidentRingPlan>> {
            let (chunks, slot_bytes, bounce_per_worker) =
                ring_geometry(specs, chunk_bytes, alignment)?;
            let in_flight = workers.min(chunks);
            if in_flight < 2 {
                return Ok(None);
            }
            let ring_bytes = in_flight
                .checked_mul(slot_bytes)
                .context("resident ring bytes overflow")?;
            let bounce_bound_bytes = in_flight
                .checked_mul(bounce_per_worker)
                .context("resident ring bounce overflow")?;
            let total = ring_bytes
                .checked_add(bounce_bound_bytes)
                .context("resident ring total host bytes overflow")?;
            if total <= budget {
                Ok(Some(ResidentRingPlan {
                    ring: true,
                    drives,
                    shards,
                    tensors: specs.len(),
                    chunks,
                    in_flight,
                    chunk_bytes,
                    slot_bytes,
                    ring_bytes,
                    bounce_bound_bytes,
                    host_available_bytes,
                    host_reserve_bytes,
                }))
            } else {
                Ok(None)
            }
        };
    for &chunk_bytes in &candidates {
        if let Some(plan) = fits(target_workers, chunk_bytes, preferred_budget)? {
            return Ok(plan);
        }
    }
    for &chunk_bytes in &candidates {
        if let Some(plan) = fits(target_workers, chunk_bytes, headroom)? {
            return Ok(plan);
        }
    }
    let floor = *candidates.last().context("ring chunk candidates empty")?;
    for workers in (2..target_workers).rev() {
        if let Some(plan) = fits(workers, floor, headroom)? {
            return Ok(plan);
        }
    }
    Ok(serial)
}

/// Host ring and bounce bytes required for `derive_resident_ring` to admit the full-worker ring
/// at its floor chunk size. Returns `0` when the batch is empty or has fewer than 2 chunks.
fn resident_ring_floor_bytes_for(
    specs: &[ResidentRingSpec],
    drives: usize,
    alignment: usize,
) -> Result<usize> {
    ensure!(
        drives > 0 && alignment > 0 && alignment.is_power_of_two(),
        "invalid resident ring drives={drives} alignment={alignment}"
    );
    let max_src = specs.iter().map(|s| s.src_bytes).max().unwrap_or(0);
    if specs.is_empty() || max_src == 0 {
        return Ok(0);
    }
    let candidates = ring_chunk_candidates(max_src);
    let floor = *candidates.last().context("ring chunk candidates empty")?;
    let (chunks, slot_bytes, bounce_per_worker) = ring_geometry(specs, floor, alignment)?;
    let in_flight = (2 * drives).clamp(4, 8).min(chunks);
    if in_flight < 2 {
        return Ok(0);
    }
    slot_bytes
        .checked_add(bounce_per_worker)
        .and_then(|per_worker| in_flight.checked_mul(per_worker))
        .context("resident ring floor host bytes overflow")
}

pub(super) fn resident_ring_floor_bytes(dir: &Path, specs: &[ResidentRingSpec]) -> Result<usize> {
    let (drives, _) = block_drive_count(dir)?;
    resident_ring_floor_bytes_for(specs, drives, align_min())
}

#[derive(Clone)]
pub(super) struct ResidentRingRequest {
    pub(super) name: String,
    pub(super) entry: TensorEntry,
    pub(super) destination: u64,
    pub(super) dest_len: usize,
    pub(super) cast: FillCast,
}

#[derive(Clone, Copy, Debug)]
struct ResidentChunk {
    request: usize,
    src_offset: usize,
    src_len: usize,
    dst_ptr: u64,
    dst_len: usize,
}

fn build_resident_chunks(
    requests: &[ResidentRingRequest],
    chunk_bytes: usize,
) -> Result<Vec<ResidentChunk>> {
    ensure!(chunk_bytes > 0, "resident ring chunk_bytes is zero");
    let mut chunks = Vec::new();
    for (index, req) in requests.iter().enumerate() {
        let expected_dst = dest_bytes_for_src_chunk(req.cast, req.entry.bytes)?;
        ensure!(
            req.dest_len == expected_dst,
            "{}: resident ring dest_len {} differs from expected {expected_dst}",
            req.name,
            req.dest_len
        );
        let step = chunk_bytes.min(req.entry.bytes.max(1));
        if matches!(req.cast, FillCast::F32ToBf16 | FillCast::F32ToFp16) {
            ensure!(
                step.is_multiple_of(4),
                "{}: narrowing step {step} is not a multiple of 4",
                req.name
            );
        } else if req.cast == FillCast::Bf16ToFp16
            || matches!(req.entry.dtype, Dtype::BF16 | Dtype::F16)
        {
            ensure!(
                step.is_multiple_of(2),
                "{}: half-width step {step} is not a multiple of 2",
                req.name
            );
        } else if req.entry.dtype == Dtype::F32 {
            ensure!(
                step.is_multiple_of(4),
                "{}: F32 step {step} is not a multiple of 4",
                req.name
            );
        }
        let mut src_offset = 0usize;
        while src_offset < req.entry.bytes {
            let src_len = step.min(req.entry.bytes - src_offset);
            let dst_offset = dest_bytes_for_src_chunk(req.cast, src_offset)?;
            let dst_len = dest_bytes_for_src_chunk(req.cast, src_len)?;
            let dst_ptr = req
                .destination
                .checked_add(u64::try_from(dst_offset)?)
                .with_context(|| format!("{}: resident ring destination overflow", req.name))?;
            chunks.push(ResidentChunk {
                request: index,
                src_offset,
                src_len,
                dst_ptr,
                dst_len,
            });
            src_offset += src_len;
        }
    }
    Ok(chunks)
}

pub(super) fn plan_resident_ring(
    component: &'static str,
    dir: &Path,
    specs: &[ResidentRingSpec],
    shards: usize,
) -> Result<ResidentRingPlan> {
    let (drives, drives_source) = block_drive_count(dir)?;
    let raw_available = usize::try_from(crate::backend::cuda::calibrate::host_memory(Path::new(
        "/",
    ))?)?;
    let live_bounce = LIVE_FILL_BOUNCE_BYTES.load(std::sync::atomic::Ordering::SeqCst);
    let available = raw_available.saturating_sub(live_bounce);
    let plan = derive_resident_ring(
        specs,
        (drives, shards),
        (available, RESIDENT_RING_HOST_RESERVE),
        align_min(),
    )?;
    if crate::backend::diagnostics_enabled() {
        eprintln!(
            "{}",
            serde_json::json!({"h3_fill_schedule": {
                "component": component,
                "decision": if plan.ring { "ring" } else { "serial" },
                "drives": plan.drives,
                "drives_source": drives_source,
                "requests": plan.tensors,
                "chunks": plan.chunks,
                "shards": plan.shards,
                "in_flight": plan.in_flight,
                "chunk_bytes": plan.chunk_bytes,
                "ring_bytes": plan.ring_bytes,
                "slot_bytes": plan.slot_bytes,
                "bounce_bound_bytes": plan.bounce_bound_bytes,
                "live_fill_bounce_bytes": live_bounce,
                "host_available_bytes": plan.host_available_bytes,
                "host_reserve_bytes": plan.host_reserve_bytes}})
        );
    }
    Ok(plan)
}

fn execute_resident_ring(
    d: &Device,
    dir: &Path,
    requests: &[ResidentRingRequest],
    chunks: &[ResidentChunk],
    plan: &ResidentRingPlan,
) -> Result<()> {
    ensure!(
        plan.ring && plan.in_flight >= 2,
        "resident ring not admitted"
    );
    ensure!(!chunks.is_empty(), "resident ring chunk list is empty");
    let ready = d
        .stream
        .record_event(Some(crate::backend::gpu::EVENT_DISABLE_TIMING))?;
    d.upload.wait(&ready)?;
    let in_flight = plan.in_flight;
    let slot_bytes = plan.slot_bytes;
    let mut pin = unsafe { d.ctx.alloc_pinned_with_flags::<u8>(plan.ring_bytes, 0)? };
    struct RingBase(*mut u8);
    unsafe impl Send for RingBase {}
    unsafe impl Sync for RingBase {}
    let producer_base = RingBase(pin.as_mut_ptr()?);
    let consumer_base = pin.as_mut_ptr()?;
    let events = (0..in_flight)
        .map(|_| {
            d.ctx
                .new_event(Some(crate::backend::gpu::EVENT_DISABLE_TIMING))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let free = Arc::new((
        std::sync::Mutex::new((0..in_flight).collect::<Vec<_>>()),
        std::sync::Condvar::new(),
    ));
    let abort = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (done_tx, done_rx) = std::sync::mpsc::channel::<Result<(usize, usize)>>();
    let producer_dir = dir.to_path_buf();
    let producer_requests = requests.to_vec();
    let producer_chunks = chunks.to_vec();
    let producer_free = Arc::clone(&free);
    let producer_abort = Arc::clone(&abort);
    let producer = std::thread::Builder::new()
        .name("resident-ring".to_owned())
        .spawn(move || -> Result<()> {
            let base = &producer_base;
            let mut reader = EntryReader::new(&producer_dir);
            let readers = reader.open_shards(
                producer_requests
                    .iter()
                    .map(|request| request.entry.shard.as_str()),
            )?;
            let order = claim_order(&producer_chunks, |chunk| {
                producer_requests[chunk.request].entry.shard.as_str()
            });
            let next = std::sync::atomic::AtomicUsize::new(0);
            std::thread::scope(|scope| -> Result<()> {
                let handles: Vec<_> = (0..in_flight)
                    .map(|_| {
                        let readers = &readers;
                        let requests = &producer_requests;
                        let chunks = &producer_chunks;
                        let order = &order;
                        let next = &next;
                        let free = &producer_free;
                        let abort = &producer_abort;
                        let done = &done_tx;
                        scope.spawn(move || -> Result<()> {
                            let mut bounce = AlignedBytes::new(align_min(), align_min())?;
                            loop {
                                let claimed =
                                    next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                                let Some(&chunk_index) = order.get(claimed) else {
                                    return Ok(());
                                };
                                if abort.load(std::sync::atomic::Ordering::SeqCst) {
                                    return Ok(());
                                }
                                let slot = {
                                    let mut guard = free.0.lock().map_err(|_| {
                                        anyhow::anyhow!("resident-ring lock poisoned")
                                    })?;
                                    loop {
                                        if let Some(slot) = guard.pop() {
                                            break slot;
                                        }
                                        if abort.load(std::sync::atomic::Ordering::SeqCst) {
                                            return Ok(());
                                        }
                                        guard = free
                                            .1
                                            .wait_timeout(
                                                guard,
                                                std::time::Duration::from_millis(100),
                                            )
                                            .map_err(|_| {
                                                anyhow::anyhow!("resident-ring lock poisoned")
                                            })?
                                            .0;
                                    }
                                };
                                let chunk = chunks[chunk_index];
                                let request = &requests[chunk.request];
                                let window = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        base.0.add(slot * slot_bytes),
                                        chunk.dst_len,
                                    )
                                };
                                let result = EntryReader::read_bounced_range(
                                    readers,
                                    &request.name,
                                    &request.entry,
                                    (chunk.src_offset, chunk.src_len),
                                    request.cast,
                                    window,
                                    &mut bounce,
                                )
                                .and_then(|()| {
                                    resident_raw_finite(
                                        &request.name,
                                        &request.entry,
                                        request.cast,
                                        window,
                                    )
                                });
                                if let Err(error) = result {
                                    abort.store(true, std::sync::atomic::Ordering::SeqCst);
                                    let _ = done.send(Err(error));
                                    return Ok(());
                                }
                                if done.send(Ok((chunk_index, slot))).is_err() {
                                    abort.store(true, std::sync::atomic::Ordering::SeqCst);
                                    return Ok(());
                                }
                            }
                        })
                    })
                    .collect();
                for handle in handles {
                    handle
                        .join()
                        .map_err(|_| anyhow::anyhow!("resident-ring worker panicked"))??;
                }
                Ok(())
            })
        })?;
    let mut received = 0usize;
    let mut inflight: Vec<usize> = Vec::new();
    let error = loop {
        let mut still = Vec::new();
        let mut polled: Result<()> = Ok(());
        for &slot in &inflight {
            match events[slot].try_is_complete() {
                Ok(true) => {
                    free.0
                        .lock()
                        .map_err(|_| anyhow::anyhow!("resident-ring lock poisoned"))?
                        .push(slot);
                    free.1.notify_all();
                }
                Ok(false) => still.push(slot),
                Err(error) => {
                    polled = Err::<(), _>(error).context("resident-ring slot event query");
                    still.push(slot);
                }
            }
        }
        inflight = still;
        if let Err(error) = polled {
            break Err(error);
        }
        match done_rx.recv_timeout(std::time::Duration::from_millis(50)) {
            Ok(Ok((chunk_index, slot))) => {
                let chunk = chunks[chunk_index];
                let window = unsafe {
                    std::slice::from_raw_parts(consumer_base.add(slot * slot_bytes), chunk.dst_len)
                };
                let recorded: Result<()> = (|| {
                    unsafe {
                        super::copy::htod_async(chunk.dst_ptr, window, &d.upload)?;
                    }
                    events[slot].record(&d.upload)?;
                    Ok(())
                })();
                if let Err(error) = recorded {
                    break Err(error.context("resident-ring slot upload"));
                }
                inflight.push(slot);
                received += 1;
                if received == chunks.len() {
                    break Ok(());
                }
            }
            Ok(Err(error)) => break Err(error),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                break Err(anyhow::anyhow!("resident-ring producer ended early"));
            }
        }
    };
    abort.store(true, std::sync::atomic::Ordering::SeqCst);
    free.1.notify_all();
    let joined = producer
        .join()
        .map_err(|_| anyhow::anyhow!("resident-ring producer panicked"));
    d.upload.synchronize()?;
    drop(pin);
    joined??;
    error?;
    Ok(())
}

pub(super) fn run_resident_ring(
    d: &Device,
    dir: &Path,
    requests: &[ResidentRingRequest],
    plan: &ResidentRingPlan,
) -> Result<()> {
    let chunks = build_resident_chunks(requests, plan.chunk_bytes)?;
    execute_resident_ring(d, dir, requests, &chunks, plan)
}

/// Round-robin claim order across the shard queues of `requests`: position-major over the
/// per-shard tensor queues, so concurrent claimers spread across shards.
pub(crate) fn claim_order<'a, T>(
    requests: &'a [T],
    shard: impl Fn(&'a T) -> &'a str,
) -> Vec<usize> {
    let mut queues: BTreeMap<&'a str, Vec<usize>> = BTreeMap::new();
    for (index, request) in requests.iter().enumerate() {
        queues.entry(shard(request)).or_default().push(index);
    }
    let queues: Vec<Vec<usize>> = queues.into_values().collect();
    let total: usize = queues.iter().map(Vec::len).sum();
    let mut order = Vec::with_capacity(total);
    let deepest = queues.iter().map(Vec::len).max().unwrap_or(0);
    for position in 0..deepest {
        for queue in &queues {
            if let Some(&index) = queue.get(position) {
                order.push(index);
            }
        }
    }
    order
}

impl OwnedRead {
    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn entry(&self) -> &TensorEntry {
        &self.entry
    }

    pub(crate) fn cast(&self) -> FillCast {
        self.cast
    }

    /// One tensor into its `dest_len` window at `dest`.
    pub(crate) fn new(
        name: &str,
        entry: &TensorEntry,
        dest: *mut u8,
        dest_len: usize,
        cast: FillCast,
    ) -> Self {
        Self {
            name: name.to_owned(),
            entry: entry.clone(),
            dest,
            dest_len,
            cast,
        }
    }
}

// SAFETY: every destination window is disjoint; only the fill batch touches it before the join.
unsafe impl Send for OwnedRead {}
unsafe impl Sync for OwnedRead {}

/// Workers a fill batch runs across: twice the shard count, clamped to `[4, 8]`, bounded by the
/// tensor count.
pub(crate) fn fill_in_flight(shards: usize, tensors: usize) -> usize {
    (2 * shards).clamp(4, 8).min(tensors.max(1))
}

/// Runs one fill batch through a fresh reader on the calling thread, across the derived
/// fill worker count.
fn run_fill_batch(dir: &Path, requests: &[OwnedRead]) -> Result<()> {
    let mut reader = EntryReader::new(dir);
    let mut batch: Vec<DirectRead<'_>> = requests
        .iter()
        .map(|request| DirectRead {
            name: &request.name,
            entry: &request.entry,
            dest: request.dest,
            dest_len: request.dest_len,
            cast: request.cast,
        })
        .collect();
    let shards = requests
        .iter()
        .map(|request| request.entry.shard.as_str())
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    let workers = fill_in_flight(shards, requests.len());
    reader.read_many_direct(&mut batch, workers)
}

/// A fill batch running on its own thread; a failed read surfaces at [`FillThread::join`] with
/// the reader's error text.
struct FillThread {
    handle: Option<std::thread::JoinHandle<Result<()>>>,
}

impl FillThread {
    fn spawn(dir: &Path, requests: Vec<OwnedRead>) -> Result<Self> {
        let dir = dir.to_path_buf();
        let handle = std::thread::Builder::new()
            .name("h3-fill".to_owned())
            .spawn(move || run_fill_batch(&dir, &requests))?;
        Ok(Self {
            handle: Some(handle),
        })
    }

    fn join(&mut self) -> Result<()> {
        let handle = self.handle.take().context("fill thread joined twice")?;
        handle
            .join()
            .map_err(|_| anyhow::anyhow!("h3-fill worker panicked"))?
    }
}

impl Drop for FillThread {
    /// An abandoned fill still completes its reads; its result surfaces only through `join`.
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle
                .join()
                .map_err(|_| anyhow::anyhow!("h3-fill worker panicked"));
        }
    }
}

/// Bounce buffers reserved by live background fills; the upper bound is one largest-tensor
/// buffer per worker.
static LIVE_FILL_BOUNCE_BYTES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Bounce bytes a fill holds reserved in [`LIVE_FILL_BOUNCE_BYTES`] until its thread is joined
/// or dropped.
struct FillBounce(usize);

impl FillBounce {
    /// Reserves `bytes`.
    fn reserve(bytes: usize) -> Self {
        LIVE_FILL_BOUNCE_BYTES.fetch_add(bytes, std::sync::atomic::Ordering::SeqCst);
        Self(bytes)
    }
}

impl Drop for FillBounce {
    fn drop(&mut self) {
        LIVE_FILL_BOUNCE_BYTES.fetch_sub(self.0, std::sync::atomic::Ordering::SeqCst);
    }
}

/// The shards a fill of `requests` reads, the readers it runs at once and the bounce bytes it
/// reserves: the readers times the largest destination.
fn fill_bounce_bound(requests: &[OwnedRead]) -> Result<(usize, usize, usize)> {
    let shards = requests
        .iter()
        .map(|request| request.entry.shard.as_str())
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    let in_flight = fill_in_flight(shards, requests.len());
    let largest = requests
        .iter()
        .map(|request| request.dest_len)
        .max()
        .unwrap_or(0);
    let bounce = in_flight
        .checked_mul(largest)
        .context("fill bounce bound overflow")?;
    Ok((shards, in_flight, bounce))
}

/// The host reserve a dense tier keeps beside its pinned layer copies: per supply worker the
/// tier spawns (the calibrated count, at most one per streamed layer) one slot and one
/// largest-tensor bounce buffer, and 4 GiB.
fn pinned_host_reserve(supply_workers: usize, slot_bytes: usize, largest: usize) -> Result<usize> {
    slot_bytes
        .checked_add(largest)
        .and_then(|per_worker| supply_workers.checked_mul(per_worker))
        .and_then(|bytes| bytes.checked_add(4 << 30))
        .context("pinned host reserve overflow")
}

enum FillSchedule {
    Background(PendingFill),
    Serial(Vec<OwnedRead>),
}

/// Derives whether a fill of `requests` runs beside the live fills within the sensed host
/// budget, and schedules it: a background fill holds its bounce bound reserved until it joins or
/// drops. `reserve` mirrors the caller's host-tier reserve ([`pinned_host_reserve`]). Serial
/// keeps the inline order; nothing is retried.
fn schedule_fill(
    component: &str,
    dir: &Path,
    requests: Vec<OwnedRead>,
    reserve: usize,
) -> Result<FillSchedule> {
    let (shards, in_flight, bound) = fill_bounce_bound(&requests)?;
    let bounce = FillBounce::reserve(bound);
    let live = LIVE_FILL_BOUNCE_BYTES.load(std::sync::atomic::Ordering::SeqCst) - bounce.0;
    let available = usize::try_from(crate::backend::cuda::calibrate::host_memory(Path::new(
        "/",
    ))?)?;
    let background = !requests.is_empty()
        && available
            .checked_sub(live)
            .and_then(|bytes| bytes.checked_sub(bounce.0))
            .is_some_and(|bytes| bytes >= reserve);
    if crate::backend::diagnostics_enabled() {
        eprintln!(
            "{}",
            serde_json::json!({"h3_fill_schedule": {
                "component": component, "decision": if background { "background" } else { "serial" },
                "requests": requests.len(), "shards": shards, "in_flight": in_flight,
                "bounce_bound_bytes": bounce.0, "live_fill_bounce_bytes": live,
                "host_available_bytes": available, "host_reserve_bytes": reserve}})
        );
    }
    if !background {
        return Ok(FillSchedule::Serial(requests));
    }
    Ok(FillSchedule::Background(PendingFill::spawn(
        dir, requests, bounce,
    )?))
}

/// One post-join finite check: `bytes` at arena offset `at` of `layer`.
impl FillCheck {
    /// The finite check for a filled window: unquantized `dtype` values, `bytes` at `at`.
    pub(crate) fn finite(
        layer: usize,
        tensor: &str,
        dtype: Dtype,
        at: usize,
        bytes: usize,
    ) -> Self {
        Self {
            layer,
            tensor: tensor.to_owned(),
            dtype,
            quant: None,
            at,
            bytes,
        }
    }
}

pub(crate) struct FillCheck {
    pub(crate) layer: usize,
    tensor: String,
    dtype: Dtype,
    quant: Option<GgmlType>,
    at: usize,
    bytes: usize,
}

/// Validates filled host-tier windows: unquantized BF16 and F32 tensors are finite.
fn check_filled_tier(
    dense: &mut crate::backend::cuda::weights::DenseStreaming,
    checks: &[FillCheck],
) -> Result<()> {
    for check in checks {
        if check.quant.is_some() {
            continue;
        }
        ensure!(
            matches!(check.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32),
            "{}: {:?} is not a finite-checkable dtype",
            check.tensor,
            check.dtype
        );
        let host = dense
            .host_layer(check.layer)?
            .with_context(|| format!("{}: host tier vanished", check.tensor))?;
        let filled = &host[check.at..check.at + check.bytes];
        let finite = match check.dtype {
            Dtype::F32 => <f32 as Element>::finite(filled),
            Dtype::F16 | Dtype::BF16 => runtime_half_finite(filled, check.dtype),
            _ => false,
        };
        ensure!(finite, "{}: nonfinite value", check.tensor);
    }
    Ok(())
}

/// A background fill plus the validation that runs once it joins. A failed read or check
/// stores its error text and replays it on every later [`PendingFill::finish`].
pub(crate) struct PendingFill {
    thread: Option<FillThread>,
    bounce: Option<FillBounce>,
    checks: Vec<FillCheck>,
    failure: Option<String>,
}

impl PendingFill {
    /// A background fill of `requests` holding the bounce reservation `bounce` until it joins
    /// or drops. A spawn that fails releases the reservation.
    fn spawn(dir: &Path, requests: Vec<OwnedRead>, bounce: FillBounce) -> Result<Self> {
        Ok(Self {
            thread: Some(FillThread::spawn(dir, requests)?),
            bounce: Some(bounce),
            checks: Vec::new(),
            failure: None,
        })
    }

    /// Joins the fill thread and releases its bounce reservation; a failed read stores the
    /// reader's error text and replays it on every later call.
    fn join_fill(&mut self) -> Result<()> {
        if let Some(text) = &self.failure {
            bail!("{text}");
        }
        if let Some(thread) = self.thread.as_mut() {
            let joined = thread.join();
            self.bounce = None;
            self.thread = None;
            if let Err(error) = joined {
                let text = format!("{error:#}");
                self.failure = Some(text.clone());
                bail!("{text}");
            }
        }
        Ok(())
    }

    /// Joins the fill and validates the filled windows; a failed read or check propagates
    /// the reader's error text and stays failed.
    fn finish(&mut self, dense: &mut crate::backend::cuda::weights::DenseStreaming) -> Result<()> {
        self.join_fill()?;
        if let Err(error) = check_filled_tier(dense, &self.checks) {
            self.failure = Some(format!("{error:#}"));
            return Err(error);
        }
        self.checks.clear();
        Ok(())
    }
}

/// Device slots the placement uses: the largest slot index plus one.
fn used_dense_slots(plan: &crate::prefill::DensePlacement) -> usize {
    plan.slots
        .iter()
        .flatten()
        .copied()
        .max()
        .map_or(0, |index| index + 1)
}

/// The dense streaming tier and its background fill. `Drop` joins a pending fill before the
/// field drops free the pinned arena the fill writes into; `ready` hands out the tier only
/// after a pending fill joined and validated.
pub(crate) struct DenseTier {
    fill: Option<PendingFill>,
    dense: crate::backend::cuda::weights::DenseStreaming,
}

impl DenseTier {
    /// Fills `dense`'s host tier: in the background when the derived host budget holds,
    /// otherwise inline. Inline fills validate before returning; background fills defer
    /// their checks to the join before the tier's first consumer.
    pub(crate) fn schedule(
        component: &'static str,
        mut dense: crate::backend::cuda::weights::DenseStreaming,
        dir: &Path,
        requests: Vec<OwnedRead>,
        checks: Vec<FillCheck>,
        (slot_count, slot_bytes, largest): (usize, usize, usize),
    ) -> Result<Self> {
        let workers = dense.supply_workers();
        if workers > 0 && crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"h3_dense_supply": {
                    "component": component, "workers": workers, "slots": slot_count, "slot_bytes": slot_bytes}})
            );
        }
        let reserve = pinned_host_reserve(
            if workers > 0 { workers } else { slot_count },
            slot_bytes,
            largest,
        )?;
        let fill = match schedule_fill(component, dir, requests, reserve)? {
            FillSchedule::Background(mut fill) => {
                fill.checks = checks;
                Some(fill)
            }
            FillSchedule::Serial(requests) => {
                run_fill_batch(dir, &requests)?;
                check_filled_tier(&mut dense, &checks)?;
                None
            }
        };
        Ok(Self { fill, dense })
    }

    /// The streaming tier, joining and validating a pending fill first. A failed fill
    /// replays its error on every call.
    fn ready(&mut self) -> Result<&mut crate::backend::cuda::weights::DenseStreaming> {
        if self.fill.is_some() {
            let mut pending = self.fill.take().expect("fill presence checked");
            if let Err(error) = pending.finish(&mut self.dense) {
                self.fill = Some(pending);
                return Err(error);
            }
        }
        Ok(&mut self.dense)
    }
}

impl Drop for DenseTier {
    fn drop(&mut self) {
        // Joins a running fill before `dense` drops and frees the arena it writes into.
        self.fill.take();
    }
}

impl EntryReader {
    fn new(dir: &Path) -> Self {
        Self {
            dir: dir.to_owned(),
            readers: BTreeMap::new(),
            staging: None,
        }
    }

    /// Copies a finite BF16 or F32 tensor into a buffer of its element type; the pageable source is consumed when the
    /// copy call returns.
    fn upload<T: Element>(
        &mut self,
        stream: &Arc<CudaStream>,
        name: &str,
        entry: &TensorEntry,
        destination: &mut CudaViewMut<'_, T>,
        fp16_weights: bool,
    ) -> Result<()> {
        ensure!(
            entry.dtype == T::DTYPE && entry.bytes == std::mem::size_of::<T>() * destination.len(),
            "{name}: {:?} {} B does not fill a {}-element {:?} buffer",
            entry.dtype,
            entry.bytes,
            destination.len(),
            T::DTYPE
        );
        let convert = fp16_weights && entry.dtype == Dtype::BF16;
        let bytes = self.read(name, entry)?;
        ensure!(T::finite(bytes), "{name}: nonfinite value");
        let mut converted = Vec::new();
        let payload = if convert {
            converted.extend_from_slice(bytes);
            crate::tensors::bf16_weight_to_fp16(name, &mut converted, true)?;
            converted.as_slice()
        } else {
            bytes
        };
        let (pointer, _record) = destination.device_ptr_mut(stream);
        unsafe {
            super::copy::htod_async(pointer, payload, stream)?;
        }
        Ok(())
    }

    /// The tensor's source bytes in a device buffer, for a quantized GGUF entry.
    fn read_device(
        &mut self,
        stream: &Arc<CudaStream>,
        name: &str,
        entry: &TensorEntry,
    ) -> Result<CudaSlice<u8>> {
        let bytes = self.read(name, entry)?;
        quant_source_finite(name, entry, bytes)?;
        let mut buffer = stream.alloc_zeros::<u8>(entry.bytes)?;
        {
            let (pointer, _record) = buffer.device_ptr_mut(stream);
            unsafe {
                super::copy::htod_async(pointer, bytes, stream)?;
            }
        }
        Ok(buffer)
    }

    /// Copies a finite BF16 or F32 tensor into host memory of exactly its size.
    fn read_into(
        &mut self,
        name: &str,
        entry: &TensorEntry,
        destination: &mut [u8],
        fp16_weights: bool,
    ) -> Result<()> {
        ensure!(
            matches!(entry.dtype, Dtype::BF16 | Dtype::F32) && entry.bytes == destination.len(),
            "{name}: {:?} {} B does not fill {} B",
            entry.dtype,
            entry.bytes,
            destination.len()
        );
        let bytes = self.read(name, entry)?;
        let finite = if entry.dtype == Dtype::F32 {
            <f32 as Element>::finite(bytes)
        } else {
            <bf16 as Element>::finite(bytes)
        };
        ensure!(finite, "{name}: nonfinite value");
        destination.copy_from_slice(bytes);
        if fp16_weights && entry.dtype == Dtype::BF16 {
            crate::tensors::bf16_weight_to_fp16(name, destination, true)?;
        }
        Ok(())
    }

    /// The tensor's bytes, read with O_DIRECT into the reusable aligned staging buffer.
    fn read(&mut self, name: &str, entry: &TensorEntry) -> Result<&[u8]> {
        self.read_range(name, entry, 0, entry.bytes)
    }

    /// Fills the pinned windows with one aligned direct read each. Readers are opened
    /// first on this thread; workers then claim single tensors round-robin across the
    /// shard queues, so every destination is written by exactly one worker.
    /// Opens one O_DIRECT reader per shard named by `shards`, reusing open ones.
    fn open_shards<'i>(
        &mut self,
        shards: impl Iterator<Item = &'i str>,
    ) -> Result<&BTreeMap<String, SpanReader>> {
        for shard in shards {
            if !self.readers.contains_key(shard) {
                let reader = SpanReader::open(&self.dir.join(shard), true)?;
                self.readers.insert(shard.to_owned(), reader);
            }
        }
        Ok(&self.readers)
    }

    fn read_many_direct(&mut self, requests: &mut [DirectRead<'_>], workers: usize) -> Result<()> {
        let mut spans: Vec<(*mut u8, usize)> = requests
            .iter()
            .map(|request| (request.dest, request.dest_len))
            .collect();
        spans.sort_unstable();
        for window in spans.windows(2) {
            ensure!(
                window[0].0.wrapping_add(window[0].1) <= window[1].0,
                "direct batch destination windows overlap"
            );
        }
        let readers =
            self.open_shards(requests.iter().map(|request| request.entry.shard.as_str()))?;
        let order = claim_order(requests, |request| request.entry.shard.as_str());
        ensure!(workers > 0, "direct batch worker count is zero");
        let in_flight = workers.min(order.len().max(1));
        let next = std::sync::atomic::AtomicUsize::new(0);
        let batch = DirectBatch(requests.as_mut_ptr().cast::<u8>());
        let batch = &batch;
        std::thread::scope(|scope| -> Result<()> {
            let handles: Vec<_> = (0..in_flight)
                .map(|_| {
                    scope.spawn(|| -> Result<()> {
                        let mut bounce = AlignedBytes::new(align_min(), align_min())?;
                        loop {
                            let claimed = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                            let Some(&index) = order.get(claimed) else {
                                return Ok(());
                            };
                            // SAFETY: each index is claimed by exactly one worker;
                            // the window is within the arena.
                            let request = unsafe { &mut *(batch.0 as *mut DirectRead).add(index) };
                            let destination = unsafe {
                                std::slice::from_raw_parts_mut(request.dest, request.dest_len)
                            };
                            Self::read_bounced(
                                readers,
                                request.name,
                                request.entry,
                                request.cast,
                                destination,
                                &mut bounce,
                            )?;
                        }
                    })
                })
                .collect();
            for handle in handles {
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("direct batch worker panicked"))??;
            }
            Ok(())
        })
    }

    /// One tensor through an aligned worker bounce into its packed destination.
    pub(super) fn read_bounced(
        readers: &BTreeMap<String, SpanReader>,
        name: &str,
        entry: &TensorEntry,
        cast: FillCast,
        destination: &mut [u8],
        bounce: &mut AlignedBytes,
    ) -> Result<()> {
        Self::read_bounced_range(
            readers,
            name,
            entry,
            (0, entry.bytes),
            cast,
            destination,
            bounce,
        )
    }

    /// Byte range `(src_offset, src_len)` of `entry` through an aligned worker bounce.
    pub(super) fn read_bounced_range(
        readers: &BTreeMap<String, SpanReader>,
        name: &str,
        entry: &TensorEntry,
        (src_offset, src_len): (usize, usize),
        cast: FillCast,
        destination: &mut [u8],
        bounce: &mut AlignedBytes,
    ) -> Result<()> {
        ensure!(
            src_offset
                .checked_add(src_len)
                .is_some_and(|end| end <= entry.bytes),
            "{name}: range {src_offset}+{src_len} outside {} B",
            entry.bytes
        );
        let reader = readers
            .get(&entry.shard)
            .with_context(|| format!("{name}: shard {} not open", entry.shard))?;
        let start = entry
            .data_start
            .checked_add(entry.data_offsets[0])
            .and_then(|v| v.checked_add(src_offset as u64))
            .context("tensor offset overflow")?;
        let align = reader.alignment as usize;
        let head = start as usize % align;
        let begin = start - head as u64;
        let width = src_len
            .checked_add(head)
            .and_then(|v| v.checked_add(align - 1))
            .context("pinned span overflow")?
            & !(align - 1);
        let width = width
            .min(usize::try_from(reader.file_len() - begin)?)
            .max(src_len + head);
        let filled = match cast {
            FillCast::Raw => {
                if entry.quant.is_none() {
                    match entry.dtype {
                        Dtype::F32 => ensure!(
                            src_offset.is_multiple_of(4) && src_len.is_multiple_of(4),
                            "{name}: unaligned F32 range {src_offset}+{src_len}"
                        ),
                        Dtype::BF16 | Dtype::F16 => ensure!(
                            src_offset.is_multiple_of(2) && src_len.is_multiple_of(2),
                            "{name}: unaligned half range {src_offset}+{src_len}"
                        ),
                        _ => {}
                    }
                }
                src_len
            }
            FillCast::Bf16ToFp16 => {
                ensure!(
                    entry.dtype == Dtype::BF16
                        && entry.quant.is_none()
                        && src_offset.is_multiple_of(2)
                        && src_len.is_multiple_of(2),
                    "{name}: BF16 to FP16 fill source"
                );
                src_len
            }
            FillCast::F32ToBf16 | FillCast::F32ToFp16 => {
                let kind = if cast == FillCast::F32ToFp16 {
                    "FP16"
                } else {
                    "BF16"
                };
                ensure!(
                    entry.dtype == Dtype::F32
                        && entry.quant.is_none()
                        && src_offset.is_multiple_of(4)
                        && src_len.is_multiple_of(4),
                    "{name}: F32 to {kind} fill source"
                );
                src_len / 2
            }
        };
        ensure!(
            destination.len() >= filled,
            "{name}: dense slot holds {} of {}",
            destination.len(),
            filled
        );
        if bounce.len() < width + align {
            *bounce = AlignedBytes::new(width + align, align)?;
        }
        let span = bounce.as_mut();
        reader.read_direct(begin, width as u64, span)?;
        let source = &span[head..head + src_len];
        match cast {
            FillCast::Raw => destination[..src_len].copy_from_slice(source),
            FillCast::Bf16ToFp16 => {
                let output = &mut destination[..src_len];
                output.copy_from_slice(source);
                crate::tensors::bf16_weight_to_fp16(name, output, true)?;
            }
            FillCast::F32ToBf16 | FillCast::F32ToFp16 => {
                let output = &mut destination[..filled];
                let fp16 = cast == FillCast::F32ToFp16;
                for (value, dst) in source
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(output.as_chunks_mut::<2>().0)
                {
                    let value = f32::from_le_bytes(*value);
                    ensure!(value.is_finite(), "{name}: nonfinite value");
                    if fp16 {
                        let narrowed = half::f16::from_f32(value);
                        ensure!(narrowed.is_finite(), "FP16 overflow for {name}");
                        *dst = narrowed.to_bits().to_le_bytes();
                    } else {
                        let narrowed = bf16::from_f32(value);
                        ensure!(narrowed.is_finite(), "BF16 overflow for {name}");
                        *dst = narrowed.to_bits().to_le_bytes();
                    }
                }
            }
        }
        Ok(())
    }

    /// Bytes `start..start + bytes` of the tensor, read with O_DIRECT into the reusable aligned staging buffer.
    fn read_range(
        &mut self,
        name: &str,
        entry: &TensorEntry,
        start: usize,
        bytes: usize,
    ) -> Result<&[u8]> {
        ensure!(
            start
                .checked_add(bytes)
                .is_some_and(|end| end <= entry.bytes),
            "{name}: range {start}+{bytes} outside {} B",
            entry.bytes
        );
        if !self.readers.contains_key(&entry.shard) {
            let reader = SpanReader::open(&self.dir.join(&entry.shard), true)?;
            self.readers.insert(entry.shard.clone(), reader);
        }
        let reader = &self.readers[&entry.shard];
        let offset = entry
            .data_start
            .checked_add(entry.data_offsets[0])
            .and_then(|offset| offset.checked_add(start as u64))
            .context("tensor offset overflow")?;
        let span = reader
            .plan(&[(offset, bytes as u64)], READ_CHUNK_BYTES)?
            .pop()
            .with_context(|| format!("{name}: no read span"))?;
        let alignment = reader.alignment as usize;
        let needed = usize::try_from(span.end - span.begin)?.next_multiple_of(alignment);
        if self.staging.as_ref().is_none_or(|s| s.len() < needed) {
            self.staging = Some(AlignedBytes::new(needed, alignment)?);
        }
        let staging = self.staging.as_mut().context("staging buffer")?;
        let begin = usize::try_from(offset - span.begin)?;
        Ok(&reader.read_span(&span, READ_CHUNK_BYTES, staging)?[begin..begin + bytes])
    }
}

fn matrix<T: crate::backend::gpu::DeviceRepr + Copy>(
    b: &CudaSlice<T>,
    s: &Arc<CudaStream>,
    rows: usize,
    width: usize,
) -> Result<Tensor<T, 2>> {
    view(
        b,
        s,
        0,
        [u32::try_from(rows)?, u32::try_from(width)?],
        [width as u64, 1],
    )
}

fn vector<T: crate::backend::gpu::DeviceRepr + Copy>(
    b: &CudaSlice<T>,
    s: &Arc<CudaStream>,
) -> Result<Tensor<T, 1>> {
    view(b, s, 0, [u32::try_from(b.len())?], [1])
}

/// Setup-time modulation tables, BF16: block rows `[layers, pairs, 6 * hidden]` in `AdalnPlan::pairs` order
/// (shift, scale, gate for attention, then for the FFN) and output-norm rows `[timesteps, 2 * hidden]` (shift, scale).
pub(crate) struct AdalnTable {
    pub blocks: CudaSlice<bf16>,
    pub norm_out: CudaSlice<bf16>,
}

/// Sorted distinct modality tags the plan's pairs address; one AdaLN weight block is read per tag.
fn adaln_tags(pairs: &[(u32, u8)]) -> Vec<u8> {
    let mut tags: Vec<u8> = pairs.iter().map(|&(_, tag)| tag).collect();
    tags.sort_unstable();
    tags.dedup();
    tags
}

/// Compact block index of `tag` among the plan's `tags`, erroring by name.
fn adaln_block(tags: &[u8], tag: u8) -> Result<usize> {
    tags.iter()
        .position(|&candidate| candidate == tag)
        .with_context(|| format!("adaln tag {tag} outside the plan's tag set"))
}

/// Flat element offset of pair `(t, tag)`'s `width` block in the compact table `[timesteps, tags.len() * width]`.
fn adaln_pair_offset(tags: &[u8], width: usize, t: u32, tag: u8) -> Result<usize> {
    Ok((t as usize * tags.len() + adaln_block(tags, tag)?) * width)
}

impl AdalnTable {
    /// Kept blocks: `[6 * hidden * tags, time_dim]` projection of the plan embedding over the plan's addressed
    /// modality tags (full 3-tag tables read every block), bias before output rounding, keeping the addressed
    /// `(timestep, tag)` slices. HyperFlow's embedding is SiLU of `mix_temb` on the two f32
    /// time embedders, rounded to BF16. When the Lt operand is FP16, the upload stores that
    /// encoding. A dropped block's modulation rows stay zero.
    pub(crate) fn build(
        d: &Device,
        blas: &mut Blas,
        transformer_dir: &Path,
        manifest: &TensorManifest,
        spec: &H3Spec,
        plan: &AdalnPlan,
    ) -> Result<Self> {
        let s = &d.stream;
        let timesteps = plan.timesteps.len();
        let width = 6 * spec.hidden;
        let modulation = width * MODALITIES as usize;
        let mut source = Source::new(transformer_dir, manifest, d.info.arch.fp16_stored_half());
        let hyperflow = spec.is_hyperflow()?;
        let time = AdalnTimeEmbedder {
            linear_1_weight: source.host_f32(
                s,
                "time_embedder.linear_1.weight",
                spec.time_hidden * spec.freq_dim,
            )?,
            linear_1_bias: source.host_f32(s, "time_embedder.linear_1.bias", spec.time_hidden)?,
            linear_2_weight: source.host_f32(
                s,
                "time_embedder.linear_2.weight",
                spec.time_dim * spec.time_hidden,
            )?,
            linear_2_bias: source.host_f32(s, "time_embedder.linear_2.bias", spec.time_dim)?,
        };
        let x_host = if hyperflow {
            ensure!(
                !plan.timesteps.is_empty() && plan.endpoints.len() == plan.timesteps.len(),
                "HyperFlow temb mix is not bound"
            );
            let gate = spec.hyperflow_gate.context("HyperFlow gate")?;
            let endpoint = AdalnTimeEmbedder {
                linear_1_weight: source.host_f32(
                    s,
                    "endpoint_time_embedder.linear_1.weight",
                    spec.time_hidden * spec.freq_dim,
                )?,
                linear_1_bias: source.host_f32(
                    s,
                    "endpoint_time_embedder.linear_1.bias",
                    spec.time_hidden,
                )?,
                linear_2_weight: source.host_f32(
                    s,
                    "endpoint_time_embedder.linear_2.weight",
                    spec.time_dim * spec.time_hidden,
                )?,
                linear_2_bias: source.host_f32(
                    s,
                    "endpoint_time_embedder.linear_2.bias",
                    spec.time_dim,
                )?,
            };
            mixed_adaln_input(
                spec,
                &time,
                &endpoint,
                &plan.timesteps,
                &plan.endpoints,
                gate,
            )?
        } else {
            adaln_input(spec, &time, &plan.timesteps)
        };
        let x = upload_runtime_half(s, d.info.arch.fp16_stored_half(), "adaln", &x_host)?;
        let tags = adaln_tags(&plan.pairs);
        let compact = width * tags.len();
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"h3_adaln_spans": {"tags": tags, "compact_modulation": compact,
                "full_modulation": modulation, "weight_block_bytes": width * spec.time_dim * 2,
                "bias_block_bytes": 2 * width}})
            );
        }
        let mut weight = s.alloc_zeros::<bf16>(compact * spec.time_dim)?;
        let mut bias = s.alloc_zeros::<bf16>(compact)?;
        let y = s.alloc_zeros::<bf16>(timesteps * compact)?;
        let mut blocks = s.alloc_zeros::<bf16>(spec.layers * plan.pairs.len() * width)?;
        let mode = LinearBiasMode::BeforeOutputRound;
        blas.prepare_biased(
            u32::try_from(timesteps)?,
            u32::try_from(compact)?,
            u32::try_from(spec.time_dim)?,
            vector(&bias, s)?,
            mode,
        )?;
        let dropped = spec.dropped_blocks.as_deref().unwrap_or(&[]);
        let weight_block = width * spec.time_dim * 2;
        for layer in 0..spec.layers {
            if dropped.contains(&layer) {
                continue;
            }
            let base = format!("transformer_blocks.{layer}.adaln_proj.linear");
            let weight_name = format!("{base}.weight");
            let quantized = manifest
                .entries
                .get(&weight_name)
                .with_context(|| format!("manifest lacks {weight_name}"))?
                .quant
                .is_some();
            if quantized {
                // GGUF adaln tensors are single quantized tensors; every quantized plan addresses all
                // modality blocks, so the compact buffers already span the whole tensor.
                ensure!(
                    tags.len() == MODALITIES as usize,
                    "{weight_name}: quantized tensor with a {}-tag plan",
                    tags.len()
                );
                source.fill(s, &weight_name, &mut weight.slice_mut(..))?;
                source.fill(s, &format!("{base}.bias"), &mut bias.slice_mut(..))?;
            } else {
                for (index, &tag) in tags.iter().enumerate() {
                    let first = usize::from(tag);
                    source.fill_span(
                        s,
                        &weight_name,
                        first * weight_block,
                        weight_block,
                        &mut weight.slice_mut(
                            index * width * spec.time_dim..(index + 1) * width * spec.time_dim,
                        ),
                    )?;
                    source.fill_span(
                        s,
                        &format!("{base}.bias"),
                        first * 2 * width,
                        2 * width,
                        &mut bias.slice_mut(index * width..(index + 1) * width),
                    )?;
                }
            }
            blas.linear_biased(
                matrix(&weight, s, compact, spec.time_dim)?,
                vector(&bias, s)?,
                matrix(&x, s, timesteps, spec.time_dim)?,
                &mut TensorMut(matrix(&y, s, timesteps, compact)?),
                mode,
            )?;
            for (pair, &(t, tag)) in plan.pairs.iter().enumerate() {
                let source = adaln_pair_offset(&tags, width, t, tag)?;
                let target = (layer * plan.pairs.len() + pair) * width;
                s.memcpy_dtod(
                    &y.slice(source..source + width),
                    &mut blocks.slice_mut(target..target + width),
                )?;
            }
        }
        let norm = 2 * spec.hidden;
        let mut norm_weight = s.alloc_zeros::<bf16>(norm * spec.time_dim)?;
        let mut norm_bias = s.alloc_zeros::<bf16>(norm)?;
        for (suffix, buffer) in [("weight", &mut norm_weight), ("bias", &mut norm_bias)] {
            let name = format!("norm_out.linear.{suffix}");
            source.fill(s, &name, &mut buffer.slice_mut(..))?;
        }
        let norm_out = s.alloc_zeros::<bf16>(timesteps * norm)?;
        blas.prepare_biased(
            u32::try_from(timesteps)?,
            u32::try_from(norm)?,
            u32::try_from(spec.time_dim)?,
            vector(&norm_bias, s)?,
            mode,
        )?;
        blas.linear_biased(
            matrix(&norm_weight, s, norm, spec.time_dim)?,
            vector(&norm_bias, s)?,
            matrix(&x, s, timesteps, spec.time_dim)?,
            &mut TensorMut(matrix(&norm_out, s, timesteps, norm)?),
            mode,
        )?;
        s.synchronize()?;
        for (name, table) in [("adaln.blocks", &blocks), ("adaln.norm_out", &norm_out)] {
            ensure!(
                !table.is_empty() && pointer(table, s) != 0,
                "{name} is not device-resident"
            );
        }
        Ok(Self { blocks, norm_out })
    }
}

/// Initial FFN chunk ceiling before weight placement.
const FFN_CHUNK_ROWS: usize = 1024;

/// Rows per FFN chunk: `rows` split evenly over `ceil(rows / FFN_CHUNK_ROWS)` chunks, so the tail chunk holds at
/// least `chunk - (chunks - 1)` rows.
fn ffn_chunk(rows: usize) -> usize {
    rows.div_ceil(rows.div_ceil(FFN_CHUNK_ROWS))
}

fn ffn_projection_family(base_family: bool, index: usize) -> bool {
    index >= 2 || base_family
}

#[cfg(any(test, feature = "cuda"))]
fn qualification_plan_family(base_family: bool, ff_in: bool) -> bool {
    ff_in && base_family
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FfnStorage {
    FullAlias,
    HalfAlias,
    Owned,
}

impl FfnStorage {
    fn as_str(self) -> &'static str {
        match self {
            Self::FullAlias => "full_alias",
            Self::HalfAlias => "half_alias",
            Self::Owned => "owned",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct FfnPlan {
    chunk: usize,
    storage: FfnStorage,
    allocation: usize,
    workspace: usize,
    tensor_cost: f64,
    launches: usize,
}

/// Real per-block FFN weight bytes, FLOPs/row, and sensed hardware throughput for chunk costing.
#[derive(Clone, Copy, Debug)]
struct FfnBlockProfile {
    dense_in_blocks: usize,
    dense_out_blocks: usize,
    int8_in_blocks: usize,
    int8_out_blocks: usize,
    lowrank_blocks: usize,
    kept_blocks: usize,
    lowrank_flops_per_row: f64,
    reload_weight_bytes: f64,
    peak_bf16_ops_s: f64,
    peak_int8_ops_s: f64,
    memory_bytes_per_second: f64,
    sms: usize,
    convrot_tile_m: usize,
    convrot_tile_n: usize,
}

impl FfnBlockProfile {
    fn has_dense_ffn(&self) -> bool {
        self.dense_in_blocks > 0 || self.dense_out_blocks > 0
    }

    fn from_manifest(
        spec: &H3Spec,
        manifest: &TensorManifest,
        lora_rank: usize,
        info: &crate::backend::setup::DeviceInfo,
    ) -> Result<Self> {
        ensure!(
            info.sms > 0
                && info.memory_bytes_per_second.is_finite()
                && info.memory_bytes_per_second > 0.0,
            "invalid device topology for FFN profile"
        );
        let peak_bf16_ops_s = info.peak_tensor_ops_per_second(false)?;
        let peak_int8_ops_s = info.peak_tensor_ops_per_second(true)?;
        let (tile_m, tile_n) = ProductKernel::MFastLdsm { stages: 2 }.tile_dims(&info.arch);
        let hyperflow = spec.is_hyperflow()?;
        let dropped = spec.dropped_blocks.as_deref().unwrap_or(&[]);
        let (h, f) = (spec.hidden, spec.ffn);
        let mut kept_blocks = 0usize;
        let mut dense_in_blocks = 0usize;
        let mut dense_out_blocks = 0usize;
        let mut int8_in_blocks = 0usize;
        let mut int8_out_blocks = 0usize;
        let mut lowrank_blocks = 0usize;
        let mut lowrank_flops_sum = 0.0f64;
        let mut reload_weight_sum = 0.0f64;
        let lora_bytes = if !hyperflow && lora_rank > 0 {
            (lora_rank * (h + 2 * f) + lora_rank * (f + h)) * std::mem::size_of::<bf16>()
        } else {
            0
        };
        for layer in 0..spec.layers {
            if hyperflow && dropped.contains(&layer) {
                continue;
            }
            kept_blocks += 1;
            let mut block_bytes = lora_bytes;
            let mut block_lowrank = false;
            for (is_in, suffix, out, input) in
                [(true, "ff.net.0.proj", 2 * f, h), (false, "ff.net.2", h, f)]
            {
                let prefix = format!("transformer_blocks.{layer}.{suffix}");
                let qweight_key = format!("{prefix}.qweight");
                let down_key = format!("{prefix}.down.weight");
                let up_key = format!("{prefix}.up.weight");
                let weight_key = format!("{prefix}.weight");
                if let Some(entry) = manifest.entries.get(&qweight_key) {
                    if is_in {
                        int8_in_blocks += 1;
                    } else {
                        int8_out_blocks += 1;
                    }
                    block_bytes = block_bytes
                        .checked_add(entry.bytes)
                        .context("Int8 FFN weight bytes")?;
                    if let Some(scale) = manifest.entries.get(&format!("{prefix}.wscale")) {
                        block_bytes = block_bytes
                            .checked_add(scale.bytes)
                            .context("Int8 FFN wscale bytes")?;
                    }
                } else if let (Some(down), Some(up)) = (
                    manifest.entries.get(&down_key),
                    manifest.entries.get(&up_key),
                ) {
                    block_lowrank = true;
                    block_bytes = block_bytes
                        .checked_add(down.bytes)
                        .and_then(|n| n.checked_add(up.bytes))
                        .context("LowRank FFN weight bytes")?;
                    let rank = spec
                        .lowrank_ranks
                        .as_ref()
                        .and_then(|ranks| ranks.get(&prefix))
                        .copied()
                        .with_context(|| format!("{prefix}: missing low-rank rank"))?;
                    let pitch = crate::minimax_h3::stored_low_rank_pitch(rank);
                    lowrank_flops_sum +=
                        2.0 * ((pitch as f64) * (input as f64) + (out as f64) * (rank as f64));
                } else if let Some(entry) = manifest.entries.get(&weight_key) {
                    if is_in {
                        dense_in_blocks += 1;
                    } else {
                        dense_out_blocks += 1;
                    }
                    block_bytes = block_bytes
                        .checked_add(entry.bytes)
                        .context("Dense FFN weight bytes")?;
                } else {
                    bail!("{prefix}: FFN projection missing from manifest");
                }
            }
            if block_lowrank {
                lowrank_blocks += 1;
            }
            reload_weight_sum += block_bytes as f64;
        }
        ensure!(kept_blocks > 0, "no kept transformer blocks in manifest");
        let denom = kept_blocks as f64;
        Ok(Self {
            dense_in_blocks,
            dense_out_blocks,
            int8_in_blocks,
            int8_out_blocks,
            lowrank_blocks,
            kept_blocks,
            lowrank_flops_per_row: lowrank_flops_sum / denom,
            reload_weight_bytes: reload_weight_sum / denom,
            peak_bf16_ops_s,
            peak_int8_ops_s,
            memory_bytes_per_second: info.memory_bytes_per_second,
            sms: info.sms,
            convrot_tile_m: tile_m as usize,
            convrot_tile_n: tile_n as usize,
        })
    }

    #[cfg(test)]
    fn dense_default(
        spec: &H3Spec,
        lora_rank: usize,
        info: &crate::backend::setup::DeviceInfo,
    ) -> Result<Self> {
        let peak_bf16_ops_s = info.peak_tensor_ops_per_second(false)?;
        let peak_int8_ops_s = info.peak_tensor_ops_per_second(true)?;
        let (tile_m, tile_n) = ProductKernel::MFastLdsm { stages: 2 }.tile_dims(&info.arch);
        let (h, f) = (spec.hidden, spec.ffn);
        let dense_bytes = (2 * f * h + h * f) * std::mem::size_of::<bf16>()
            + (lora_rank * (h + 2 * f) + lora_rank * (f + h)) * std::mem::size_of::<bf16>();
        let kept = spec.layers.max(1);
        Ok(Self {
            dense_in_blocks: kept,
            dense_out_blocks: kept,
            int8_in_blocks: 0,
            int8_out_blocks: 0,
            lowrank_blocks: 0,
            kept_blocks: kept,
            lowrank_flops_per_row: 0.0,
            reload_weight_bytes: dense_bytes as f64,
            peak_bf16_ops_s,
            peak_int8_ops_s,
            memory_bytes_per_second: info.memory_bytes_per_second,
            sms: info.sms,
            convrot_tile_m: tile_m as usize,
            convrot_tile_n: tile_n as usize,
        })
    }

    fn reload_seconds(&self, chunks: usize) -> f64 {
        (chunks as f64) * self.reload_weight_bytes / self.memory_bytes_per_second
    }

    fn stored_compute_seconds_and_launches(
        &self,
        total_rows: usize,
        chunk: usize,
        spec: &H3Spec,
    ) -> (f64, usize) {
        let mut seconds = 0.0f64;
        let mut launches = 0usize;
        let kept = self.kept_blocks.max(1) as f64;
        let (h, f) = (spec.hidden, spec.ffn);
        for (rows, count) in [(chunk, total_rows / chunk), (total_rows % chunk, 1)] {
            if rows == 0 || count == 0 {
                continue;
            }
            let m_tiles = rows.div_ceil(self.convrot_tile_m);
            for (proj_blocks, out, input) in [
                (self.int8_in_blocks, 2 * f, h),
                (self.int8_out_blocks, h, f),
            ] {
                if proj_blocks == 0 {
                    continue;
                }
                let n_tiles = out.div_ceil(self.convrot_tile_n);
                let ctas = (m_tiles * n_tiles).max(1);
                let wave_cost = (ctas.div_ceil(self.sms) * self.sms) as f64 / ctas as f64;
                let flops = 2.0 * (rows as f64) * (out as f64) * (input as f64) * wave_cost;
                seconds +=
                    ((proj_blocks as f64 / kept) * flops * (count as f64)) / self.peak_int8_ops_s;
            }
            if self.lowrank_blocks > 0 {
                seconds += (self.lowrank_flops_per_row * (rows as f64) * (count as f64))
                    / self.peak_bf16_ops_s;
            }
            let per_chunk = if self.lowrank_blocks > 0 {
                5
            } else if self.int8_in_blocks > 0 || self.int8_out_blocks > 0 {
                4
            } else {
                0
            };
            launches += count * per_chunk;
        }
        (seconds, launches)
    }

    fn stored_choices(
        &self,
        (total_rows, baseline_chunk, attention_elems, budget): (usize, usize, usize, usize),
        spec: &H3Spec,
    ) -> Result<Vec<FfnPlan>> {
        ensure!(
            !self.has_dense_ffn(),
            "stored FFN choices called on a profile with dense FFN blocks"
        );
        let mut choices = Vec::new();
        for chunks in 1..=total_rows.div_ceil(baseline_chunk) {
            let chunk = total_rows.div_ceil(chunks);
            let tail = total_rows % chunk;
            if tail > 0 && tail <= crate::linear_plan::MAX_SKINNY_ROWS {
                continue;
            }
            let (storage, allocation) =
                FfnPlan::storage_for(chunk, baseline_chunk, attention_elems, spec.ffn)?;
            if allocation > budget {
                continue;
            }
            let (compute_s, launches) =
                self.stored_compute_seconds_and_launches(total_rows, chunk, spec);
            choices.push(FfnPlan {
                chunk,
                storage,
                allocation,
                workspace: 0,
                tensor_cost: self.reload_seconds(total_rows.div_ceil(chunk)) + compute_s,
                launches,
            });
        }
        ensure!(
            choices
                .iter()
                .any(|p| p.chunk == baseline_chunk && p.allocation == 0),
            "existing FFN plan missing from workspace choices"
        );
        Ok(choices)
    }
}

impl FfnPlan {
    /// Max FFN chunk rows where `hidden [chunk, 2*ffn]` at offset 0 and 256-byte-aligned
    /// `gated [chunk, ffn]` at the high end of `attention_kv` fit disjointly (`0 B` new allocation).
    fn full_alias_capacity(attention_kv_elems: usize, ffn: usize) -> Result<usize> {
        ensure!(ffn > 0, "zero FFN width");
        let hidden = ffn.checked_mul(2).context("FFN hidden width overflow")?;
        let per_row = hidden.checked_add(ffn).context("FFN row width overflow")?;
        let mut cap = attention_kv_elems / per_row;
        while cap > 0 {
            let hidden_elems = cap.checked_mul(hidden).context("FFN hidden elements")?;
            let gated_elems = cap.checked_mul(ffn).context("FFN gated elements")?;
            if let Some(tail) = attention_kv_elems.checked_sub(gated_elems) {
                let gated_offset = tail & !127usize;
                if hidden_elems <= gated_offset {
                    break;
                }
            }
            cap -= 1;
        }
        Ok(cap)
    }

    /// Max FFN chunk rows where `hidden [chunk, 2*ffn]` aliases `attention_kv` (`gated` owned).
    fn half_alias_capacity(attention_kv_elems: usize, ffn: usize) -> Result<usize> {
        ensure!(ffn > 0, "zero FFN width");
        let hidden = ffn.checked_mul(2).context("FFN hidden width overflow")?;
        Ok(attention_kv_elems / hidden)
    }

    fn gated_allocation(chunk: usize, ffn: usize) -> Result<usize> {
        chunk
            .checked_mul(ffn)
            .and_then(|n| n.checked_mul(std::mem::size_of::<bf16>()))
            .context("FFN gated workspace extent overflow")
    }

    fn allocation(chunk: usize, ffn: usize) -> Result<usize> {
        chunk
            .checked_mul(ffn)
            .and_then(|n| n.checked_mul(3 * std::mem::size_of::<bf16>()))
            .context("FFN workspace extent overflow")
    }

    fn storage_for(
        chunk: usize,
        baseline_chunk: usize,
        attention_kv_elems: usize,
        ffn: usize,
    ) -> Result<(FfnStorage, usize)> {
        if chunk <= Self::full_alias_capacity(attention_kv_elems, ffn)? {
            Ok((FfnStorage::FullAlias, 0))
        } else if chunk == baseline_chunk {
            Ok((FfnStorage::Owned, 0))
        } else if chunk <= Self::half_alias_capacity(attention_kv_elems, ffn)? {
            Ok((FfnStorage::HalfAlias, Self::gated_allocation(chunk, ffn)?))
        } else {
            Ok((FfnStorage::Owned, Self::allocation(chunk, ffn)?))
        }
    }

    fn select(choices: &[Self], budget: usize) -> Result<Self> {
        let mut best = None;
        for &plan in choices {
            let allocation = plan
                .allocation
                .checked_add(plan.workspace)
                .context("FFN allocation overflow")?;
            if allocation > budget {
                continue;
            }
            ensure!(
                plan.tensor_cost.is_finite() && plan.tensor_cost >= 0.0,
                "invalid FFN tensor cost"
            );
            let score = (plan.tensor_cost, plan.launches, allocation);
            if best.as_ref().is_none_or(|(_, previous)| score < *previous) {
                best = Some((plan, score));
            }
        }
        Ok(best
            .context("no FFN plan fits the measured workspace budget")?
            .0)
    }
}
/// Threads per hidden-width RMSNorm row: 672 eight-element vectors of a 5376 row fit one register pass.
const HIDDEN_NORM_THREADS: u32 = 768;
/// Threads per head-width RMSNorm row.
const HEAD_NORM_THREADS: u32 = 32;
/// Heads per CTA (`8` warps) and threads per CTA for fused DiT head RMSNorm + split-half RoPE.
const QK_ROPE_WARPS: usize = 8;
const QK_ROPE_THREADS: u32 = 256;

/// A vector view and its owned allocation or shared byte arena.
struct VectorWeight<T> {
    tensor: Tensor<T, 1>,
    _owned: Option<CudaSlice<T>>,
    _arena: Option<Arc<CudaSlice<u8>>>,
}

/// One base linear: dense BF16, int8 convrot (`qweight` `[out, in]`, `wscale` `[out]`), or `up(down(x))`.
enum BlockLinear {
    Dense {
        weight: Tensor<bf16, 2>,
        owned: Option<CudaSlice<bf16>>,
    },
    Int8 {
        qweight: Tensor<i8, 2>,
        wscale: VectorWeight<f32>,
        group: u32,
        owned: Option<CudaSlice<i8>>,
    },
    LowRank {
        down: Tensor<bf16, 2>,
        up: Tensor<bf16, 2>,
        owned: Vec<CudaSlice<bf16>>,
    },
}

/// One block's weights. `linears` is `LINEAR_ROLES` order. Dense MiniMax views point into `storage` or a streaming
/// slot. A dropped block's `linears` are 1×1 views of the vector arena and `dropped` is set.
pub(crate) struct BlockWeights {
    norm1: VectorWeight<bf16>,
    norm2: VectorWeight<bf16>,
    norm_q: VectorWeight<bf16>,
    norm_k: VectorWeight<bf16>,
    linears: [BlockLinear; 6],
    storage: Option<CudaSlice<bf16>>,
    dropped: bool,
    qkv_a: CudaSlice<bf16>,
    q_b: CudaSlice<bf16>,
    k_b: CudaSlice<bf16>,
    v_b: CudaSlice<bf16>,
    out_a: CudaSlice<bf16>,
    out_b: CudaSlice<bf16>,
    in_a: CudaSlice<bf16>,
    in_b: CudaSlice<bf16>,
    ffo_a: CudaSlice<bf16>,
    ffo_b: CudaSlice<bf16>,
    rank: usize,
}

/// A checkpoint directory read through its manifest.
pub(crate) struct Source<'a> {
    reader: EntryReader,
    manifest: &'a TensorManifest,
    fp16_weights: bool,
    quant: OnceLock<QuantKernels>,
    vectors: Option<(VectorArenaLayout, Arc<CudaSlice<u8>>)>,
    #[cfg(test)]
    vector_bytes: Option<Vec<u8>>,
}

impl<'a> Source<'a> {
    pub(crate) fn new(dir: &Path, manifest: &'a TensorManifest, fp16_weights: bool) -> Self {
        Self {
            reader: EntryReader::new(dir),
            manifest,
            fp16_weights,
            quant: OnceLock::new(),
            vectors: None,
            #[cfg(test)]
            vector_bytes: None,
        }
    }

    fn quant_kernels(&self, s: &Arc<CudaStream>) -> Result<&QuantKernels> {
        if let Some(kernels) = self.quant.get() {
            return Ok(kernels);
        }
        let kernels = QuantKernels::new(s.context())?;
        let _ = self.quant.set(kernels);
        self.quant.get().context("quant kernels")
    }

    fn fill<T: Element>(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        destination: &mut CudaViewMut<'_, T>,
    ) -> Result<()> {
        let entry = self
            .manifest
            .entries
            .get(name)
            .with_context(|| format!("manifest lacks {name}"))?;
        let quant = match entry.quant {
            Some(quant) => quant,
            None => {
                return self
                    .reader
                    .upload(s, name, entry, destination, self.fp16_weights);
            }
        };
        match quant {
            GgmlType::F32 | GgmlType::Bf16 => {
                self.reader
                    .upload(s, name, entry, destination, self.fp16_weights)
            }
            GgmlType::F16 | GgmlType::Q4_0 => {
                let src = self.reader.read_device(s, name, entry)?;
                let kernels = self.quant_kernels(s)?;
                let elements = destination.len();
                let (pointer, _record) = destination.device_ptr_mut(s);
                kernels.dequant(
                    s,
                    name,
                    entry,
                    DequantCopy {
                        source: src.device_ptr(s).0,
                        destination: pointer,
                        elements,
                        dtype: T::DTYPE,
                    },
                )?;
                Ok(())
            }
            other => bail!("{name}: unsupported GGUF type {other:?}"),
        }
    }

    /// `bytes` of an unquantized tensor at entry-relative byte `first`, read through the shared staging path
    /// (`EntryReader::read_range`) into `destination`; no second reader.
    fn fill_span<T: Element>(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        first: usize,
        bytes: usize,
        destination: &mut CudaViewMut<'_, T>,
    ) -> Result<()> {
        let entry = self
            .manifest
            .entries
            .get(name)
            .with_context(|| format!("manifest lacks {name}"))?;
        ensure!(
            entry.quant.is_none() && entry.dtype == T::DTYPE,
            "{name}: span fill needs an unquantized {:?} tensor, found {:?} quant {:?}",
            T::DTYPE,
            entry.dtype,
            entry.quant
        );
        ensure!(
            destination.len() * std::mem::size_of::<T>() == bytes,
            "{name}: span {bytes} B does not fill a {}-element {:?} buffer",
            destination.len(),
            T::DTYPE
        );
        let convert = self.fp16_weights && entry.dtype == Dtype::BF16;
        let slice = self.reader.read_range(name, entry, first, bytes)?;
        ensure!(T::finite(slice), "{name}: nonfinite value");
        let mut converted = Vec::new();
        let payload = if convert {
            converted.extend_from_slice(slice);
            crate::tensors::bf16_weight_to_fp16(name, &mut converted, true)?;
            converted.as_slice()
        } else {
            slice
        };
        let (pointer, _record) = destination.device_ptr_mut(s);
        unsafe {
            super::copy::htod_async(pointer, payload, s)?;
        }
        Ok(())
    }

    fn tensor<T: Element + crate::backend::gpu::ValidAsZeroBits>(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        elements: usize,
    ) -> Result<CudaSlice<T>> {
        #[cfg(test)]
        let free_before = s.context().mem_get_info()?.0;
        let mut buffer = s.alloc_zeros::<T>(elements)?;
        self.fill(s, name, &mut buffer.slice_mut(..))?;
        #[cfg(test)]
        eprintln!(
            "{}",
            serde_json::json!({"h3_allocation_tensor": {
                "name": name, "dtype": format!("{:?}", T::DTYPE),
                "logical_bytes": elements * std::mem::size_of::<T>(),
                "free_before": free_before, "free_after": s.context().mem_get_info()?.0,
                "synchronized": false
            }})
        );
        Ok(buffer)
    }

    fn host_f32(&mut self, s: &Arc<CudaStream>, name: &str, elements: usize) -> Result<Vec<f32>> {
        let tensor = self.tensor::<f32>(s, name, elements)?;
        s.clone_dtoh(&tensor)
            .with_context(|| format!("copy {name} to host"))
    }

    fn vector<T: Element + crate::backend::gpu::ValidAsZeroBits + Copy>(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        elements: usize,
    ) -> Result<VectorWeight<T>> {
        if let Some((layout, buffer)) = &self.vectors {
            let &(offset, bytes, dtype) = layout
                .offsets
                .get(name)
                .with_context(|| format!("vector arena lacks {name}"))?;
            ensure!(
                dtype == T::DTYPE && bytes == elements * std::mem::size_of::<T>(),
                "{name}: vector arena type or extent"
            );
            let ptr = pointer(buffer, s)
                .checked_add(u64::try_from(offset)?)
                .context("vector arena address overflow")?;
            return Ok(VectorWeight {
                tensor: unsafe {
                    Tensor::new(ptr, [u32::try_from(elements)?], [1], u64::try_from(bytes)?)?
                },
                _owned: None,
                _arena: Some(buffer.clone()),
            });
        }
        let owned = self.tensor::<T>(s, name, elements)?;
        let tensor = view(&owned, s, 0, [u32::try_from(elements)?], [1])?;
        Ok(VectorWeight {
            tensor,
            _owned: Some(owned),
            _arena: None,
        })
    }

    fn pack_vectors(&mut self, s: &Arc<CudaStream>, spec: &H3Spec) -> Result<()> {
        ensure!(self.vectors.is_none(), "vector arena already loaded");
        let layout = VectorArenaLayout::new(self.manifest, spec)?;
        let dropped = spec
            .dropped_blocks
            .as_deref()
            .context("HyperFlow dropped blocks")?;
        let mut bytes = vec![0u8; layout.bytes];
        for (name, &(offset, len, dtype)) in &layout.offsets {
            if let Some(entry) = self.manifest.entries.get(name) {
                ensure!(
                    entry.load
                        && entry.dtype == dtype
                        && entry.bytes == len
                        && entry.quant.is_none(),
                    "{name}: vector arena manifest extent or type"
                );
                self.reader.read_into(
                    name,
                    entry,
                    &mut bytes[offset..offset + len],
                    self.fp16_weights,
                )?;
            } else {
                ensure!(
                    dropped
                        .iter()
                        .any(|layer| name.starts_with(&format!("transformer_blocks.{layer}."))),
                    "manifest lacks vector arena tensor {name}"
                );
            }
        }
        let buffer = Arc::new(s.clone_htod(&bytes)?);
        #[cfg(test)]
        {
            self.vector_bytes = Some(bytes);
        }
        self.vectors = Some((layout, buffer));
        Ok(())
    }
}

/// Roles of `BlockWeights::linears`, in order.
const LINEAR_ROLES: [&str; 6] = [
    "attn.to_q.weight",
    "attn.to_k.weight",
    "attn.to_v.weight",
    "attn.to_out.0.weight",
    "ff.net.0.proj.weight",
    "ff.net.2.weight",
];
const Q: usize = 0;
const K: usize = 1;
const V: usize = 2;
const OUT: usize = 3;
const FF_IN: usize = 4;
const FF_OUT: usize = 5;

/// Element offset and shape of each loaded matrix of `block` in manifest name order, the order `DenseStreaming`
/// fills a layer slot in, and the block's total matrix elements.
type MatrixLayout = BTreeMap<String, (usize, [u32; 2])>;

fn matrix_layout(
    manifest: &TensorManifest,
    block: &str,
    roles: &[&str],
) -> Result<(MatrixLayout, usize)> {
    let prefix = format!("{block}.");
    let mut layout = BTreeMap::new();
    let mut elements = 0usize;
    for (name, entry) in &manifest.entries {
        let Some(role) = name.strip_prefix(&prefix) else {
            continue;
        };
        if !entry.load || entry.shape.len() != 2 {
            continue;
        }
        ensure!(entry.dtype == Dtype::BF16, "{name} is not BF16");
        layout.insert(
            role.to_owned(),
            (
                elements,
                [
                    u32::try_from(entry.shape[0])?,
                    u32::try_from(entry.shape[1])?,
                ],
            ),
        );
        elements += entry.shape[0] * entry.shape[1];
    }
    ensure!(
        layout.len() == roles.len() && roles.iter().all(|r| layout.contains_key(*r)),
        "{block}: matrix set {:?}",
        layout.keys().collect::<Vec<_>>()
    );
    Ok((layout, elements))
}

impl BlockWeights {
    /// Base linears read into one owned buffer in `matrix_layout` order.
    pub(crate) fn resident<const LORA: bool>(
        s: &Arc<CudaStream>,
        spec: &H3Spec,
        rank: usize,
        block: &str,
        base: &mut Source<'_>,
        lora: Option<&mut Source<'_>>,
    ) -> Result<Self> {
        let (layout, elements) = matrix_layout(base.manifest, block, &LINEAR_ROLES)?;
        let mut storage = s.alloc_zeros::<bf16>(elements)?;
        for (role, (offset, shape)) in &layout {
            let count = shape[0] as usize * shape[1] as usize;
            base.fill(
                s,
                &format!("{block}.{role}"),
                &mut storage.slice_mut(*offset..offset + count),
            )?;
        }
        let at = pointer(&storage, s);
        let mut weights =
            Self::with_linears::<LORA>(s, spec, rank, block, (at, &layout), base, lora)?;
        weights.storage = Some(storage);
        Ok(weights)
    }

    /// Base linears read from the `DenseStreaming` slot at `slot`, valid between the layer's `begin` and `end`.
    pub(crate) fn streamed<const LORA: bool>(
        s: &Arc<CudaStream>,
        spec: &H3Spec,
        rank: usize,
        block: &str,
        slot: u64,
        base: &mut Source<'_>,
        lora: Option<&mut Source<'_>>,
    ) -> Result<Self> {
        let (layout, _) = matrix_layout(base.manifest, block, &LINEAR_ROLES)?;
        Self::with_linears::<LORA>(s, spec, rank, block, (slot, &layout), base, lora)
    }

    fn with_linears<const LORA: bool>(
        s: &Arc<CudaStream>,
        spec: &H3Spec,
        rank: usize,
        block: &str,
        (at, layout): (u64, &MatrixLayout),
        base: &mut Source<'_>,
        lora: Option<&mut Source<'_>>,
    ) -> Result<Self> {
        let mut linears = Vec::with_capacity(LINEAR_ROLES.len());
        for role in LINEAR_ROLES {
            let (offset, shape) = layout[role];
            let bytes = 2 * u64::from(shape[0]) * u64::from(shape[1]);
            linears.push(BlockLinear::Dense {
                weight: unsafe {
                    Tensor::new(
                        at + 2 * offset as u64,
                        shape,
                        [u64::from(shape[1]), 1],
                        bytes,
                    )?
                },
                owned: None,
            });
        }
        let linears: [BlockLinear; 6] = linears
            .try_into()
            .map_err(|_| anyhow::anyhow!("block linear count"))?;
        Self::with_linears_ready::<LORA>(s, spec, rank, block, linears, base, lora)
    }

    fn with_linears_ready<const LORA: bool>(
        s: &Arc<CudaStream>,
        spec: &H3Spec,
        rank: usize,
        block: &str,
        linears: [BlockLinear; 6],
        base: &mut Source<'_>,
        lora: Option<&mut Source<'_>>,
    ) -> Result<Self> {
        ensure!(
            LORA == lora.is_some(),
            "{block}: LoRA source does not match the block mode"
        );
        let (h, w, f) = (spec.hidden, spec.heads * spec.head_dim, spec.ffn);
        let mut n =
            |name: &str, count: usize| base.vector(s, &format!("{block}.{name}.weight"), count);
        let (norm1, norm2) = (n("norm1", h)?, n("norm2", h)?);
        let (norm_q, norm_k) = (
            n("attn.norm_q", spec.head_dim)?,
            n("attn.norm_k", spec.head_dim)?,
        );
        let (qkv_a, q_b, k_b, v_b, out_a, out_b, in_a, in_b, ffo_a, ffo_b, rank) = if LORA {
            let lora = lora.context("LoRA block without a source")?;
            let r = rank;
            let mut qkv_a = s.alloc_zeros::<bf16>(3 * r * h)?;
            for (i, name) in ["to_q", "to_k", "to_v"].iter().enumerate() {
                lora.fill(
                    s,
                    &format!("{block}.attn.{name}.lora_A.default.weight"),
                    &mut qkv_a.slice_mut(i * r * h..(i + 1) * r * h),
                )?;
            }
            let mut l = |name: &str, factor: &str, count: usize| {
                lora.tensor(
                    s,
                    &format!("{block}.{name}.lora_{factor}.default.weight"),
                    count,
                )
            };
            (
                qkv_a,
                l("attn.to_q", "B", w * r)?,
                l("attn.to_k", "B", w * r)?,
                l("attn.to_v", "B", w * r)?,
                l("attn.to_out.0", "A", r * w)?,
                l("attn.to_out.0", "B", h * r)?,
                l("ff.net.0.proj", "A", r * h)?,
                l("ff.net.0.proj", "B", 2 * f * r)?,
                l("ff.net.2", "A", r * f)?,
                l("ff.net.2", "B", h * r)?,
                r,
            )
        } else {
            ensure!(rank == 0, "{block}: rank {rank} without LoRA");
            let empty = || s.alloc_zeros::<bf16>(0);
            (
                empty()?,
                empty()?,
                empty()?,
                empty()?,
                empty()?,
                empty()?,
                empty()?,
                empty()?,
                empty()?,
                empty()?,
                0,
            )
        };
        for linear in &linears {
            linear.retain_resident(s)?;
        }
        Ok(Self {
            q_b,
            k_b,
            v_b,
            out_a,
            out_b,
            in_a,
            in_b,
            ffo_a,
            ffo_b,
            norm1,
            norm2,
            norm_q,
            norm_k,
            linears,
            storage: None,
            dropped: false,
            qkv_a,
            rank,
        })
    }

    /// No checkpoint tensors. `block_forward` returns the input.
    fn identity(
        s: &Arc<CudaStream>,
        spec: &H3Spec,
        base: &mut Source<'_>,
        layer: usize,
    ) -> Result<Self> {
        let block = format!("transformer_blocks.{layer}");
        let storage = base.vector::<bf16>(s, &format!("{block}.identity"), 1)?;
        let weight = unsafe { Tensor::new(storage.tensor.ptr, [1, 1], [1, 1], 2)? };
        let linears = std::array::from_fn(|_| BlockLinear::Dense {
            weight,
            owned: None,
        });
        let empty = || s.alloc_zeros::<bf16>(0);
        Ok(Self {
            norm1: base.vector(s, &format!("{block}.norm1.weight"), spec.hidden)?,
            norm2: base.vector(s, &format!("{block}.norm2.weight"), spec.hidden)?,
            norm_q: base.vector(s, &format!("{block}.attn.norm_q.weight"), spec.head_dim)?,
            norm_k: base.vector(s, &format!("{block}.attn.norm_k.weight"), spec.head_dim)?,
            linears,
            storage: None,
            dropped: true,
            qkv_a: empty()?,
            q_b: empty()?,
            k_b: empty()?,
            v_b: empty()?,
            out_a: empty()?,
            out_b: empty()?,
            in_a: empty()?,
            in_b: empty()?,
            ffo_a: empty()?,
            ffo_b: empty()?,
            rank: 0,
        })
    }

    /// Stored HyperFlow factors. `slot` is `(base, packed offsets, allocation bytes)`; resident factors are owned.
    fn stored(
        s: &Arc<CudaStream>,
        spec: &H3Spec,
        block: &str,
        base: &mut Source<'_>,
        slot: Option<FactorSlot<'_>>,
    ) -> Result<Self> {
        let mut linears = Vec::with_capacity(LINEAR_ROLES.len());
        for role in LINEAR_ROLES {
            let suffix = role.strip_suffix(".weight").context("linear role")?;
            let name = format!("{block}.{suffix}");
            linears.push(match spec.linear_storage(&name)? {
                LinearStorage::Dense => dense_factor(s, base, slot, &format!("{name}.weight"))?,
                LinearStorage::Int8 { group } => int8_factor(s, base, slot, &name, group)?,
                LinearStorage::LowRank { rank } => low_rank_factor(s, base, slot, &name, rank)?,
            });
        }
        let linears: [BlockLinear; 6] = linears
            .try_into()
            .map_err(|_| anyhow::anyhow!("block linear count"))?;
        Self::with_linears_ready::<false>(s, spec, 0, block, linears, base, None)
    }
}

type FactorSlot<'a> = (u64, &'a [(String, usize)], usize);

fn packed_offset(packed: &[(String, usize)], name: &str) -> Result<usize> {
    packed
        .iter()
        .find(|(entry, _)| entry == name)
        .map(|(_, offset)| *offset)
        .with_context(|| format!("{name} is outside the block slot"))
}

fn view_at<T: Copy>(base: u64, offset: usize, rows: usize, cols: usize) -> Result<Tensor<T, 2>> {
    let ptr = base
        .checked_add(u64::try_from(offset)?)
        .context("stored factor address")?;
    let span = u64::try_from(rows)?
        .checked_mul(u64::try_from(cols)?)
        .and_then(|elements| elements.checked_mul(std::mem::size_of::<T>() as u64))
        .context("stored factor bytes")?;
    ensure!(
        offset.is_multiple_of(16) && ptr.is_multiple_of(16),
        "stored factor alignment"
    );
    unsafe {
        Tensor::new(
            ptr,
            [u32::try_from(rows)?, u32::try_from(cols)?],
            [u64::try_from(cols)?, 1],
            span,
        )
    }
}

fn factor_shape(base: &Source<'_>, name: &str, dtype: Dtype) -> Result<(usize, usize)> {
    let entry = base
        .manifest
        .entries
        .get(name)
        .with_context(|| format!("manifest lacks {name}"))?;
    ensure!(
        entry.dtype == dtype && entry.shape.len() == 2 && entry.load,
        "{name} stored layout"
    );
    Ok((entry.shape[0], entry.shape[1]))
}

fn dense_factor(
    s: &Arc<CudaStream>,
    base: &mut Source<'_>,
    slot: Option<FactorSlot<'_>>,
    name: &str,
) -> Result<BlockLinear> {
    let (rows, cols) = factor_shape(base, name, Dtype::BF16)?;
    if let Some((ptr, packed, _)) = slot {
        Ok(BlockLinear::Dense {
            weight: view_at(ptr, packed_offset(packed, name)?, rows, cols)?,
            owned: None,
        })
    } else {
        let owned = base.tensor::<bf16>(s, name, rows * cols)?;
        let weight = matrix(&owned, s, rows, cols)?;
        Ok(BlockLinear::Dense {
            weight,
            owned: Some(owned),
        })
    }
}

fn int8_factor(
    s: &Arc<CudaStream>,
    base: &mut Source<'_>,
    slot: Option<FactorSlot<'_>>,
    name: &str,
    group: u32,
) -> Result<BlockLinear> {
    let qname = format!("{name}.qweight");
    let (rows, cols) = factor_shape(base, &qname, Dtype::I8)?;
    let group_usize = usize::try_from(group)?;
    ensure!(
        group_usize > 0 && cols.is_multiple_of(group_usize),
        "{name} convrot group {group}"
    );
    let optin = crate::backend::cuda::optin_shared_bytes(s.context())?;
    crate::convrot::ensure_group(group, optin).with_context(|| format!("{name} convrot group"))?;
    let wscale = base.vector::<f32>(s, &format!("{name}.wscale"), rows)?;
    let (qweight, owned) = if let Some((ptr, packed, _)) = slot {
        (
            view_at(ptr, packed_offset(packed, &qname)?, rows, cols)?,
            None,
        )
    } else {
        let owned = base.tensor::<i8>(s, &qname, rows * cols)?;
        let qweight = view(
            &owned,
            s,
            0,
            [u32::try_from(rows)?, u32::try_from(cols)?],
            [u64::try_from(cols)?, 1],
        )?;
        (qweight, Some(owned))
    };
    Ok(BlockLinear::Int8 {
        qweight,
        wscale,
        group,
        owned,
    })
}

fn low_rank_overread(name: &str, rank: usize, k: usize) -> Result<(usize, usize)> {
    let pitch = crate::minimax_h3::stored_low_rank_pitch(rank);
    let bytes = pitch
        .checked_mul(k)
        .and_then(|n| n.checked_mul(2))
        .with_context(|| format!("{name} low-rank down allocation"))?;
    Ok((pitch, bytes))
}

fn low_rank_factor(
    s: &Arc<CudaStream>,
    base: &mut Source<'_>,
    slot: Option<FactorSlot<'_>>,
    name: &str,
    rank: usize,
) -> Result<BlockLinear> {
    let down_name = format!("{name}.down.weight");
    let up_name = format!("{name}.up.weight");
    let (down_rows, down_cols) = factor_shape(base, &down_name, Dtype::BF16)?;
    let (up_rows, up_cols) = factor_shape(base, &up_name, Dtype::BF16)?;
    ensure!(
        down_rows == rank && up_cols == rank && rank > 0,
        "{name} low-rank {rank}"
    );
    let (pitch, bytes) = low_rank_overread(&down_name, rank, down_cols)?;
    if let Some((ptr, packed, allocation)) = slot {
        let offset = packed_offset(packed, &down_name)?;
        ensure!(
            offset
                .checked_add(bytes)
                .is_some_and(|end| end <= allocation),
            "{down_name}: low-rank over-read exceeds the allocation"
        );
        Ok(BlockLinear::LowRank {
            down: view_at(ptr, offset, pitch, down_cols)?,
            up: view_at(ptr, packed_offset(packed, &up_name)?, up_rows, up_cols)?,
            owned: Vec::new(),
        })
    } else {
        let elements = pitch
            .checked_mul(down_cols)
            .with_context(|| format!("{down_name} low-rank down allocation"))?;
        let stored = rank
            .checked_mul(down_cols)
            .with_context(|| format!("{down_name} low-rank down allocation"))?;
        let mut down_owned = s.alloc_zeros::<bf16>(elements)?;
        base.fill(s, &down_name, &mut down_owned.slice_mut(..stored))?;
        let base_ptr = pointer(&down_owned, s);
        let span = u64::try_from(
            down_owned
                .len()
                .checked_mul(2)
                .context("resident factor bytes")?,
        )?;
        let end = base_ptr
            .checked_add(span)
            .context("resident factor bytes")?;
        ensure!(
            base_ptr
                .checked_add(u64::try_from(bytes)?)
                .is_some_and(|stop| stop <= end),
            "{down_name}: low-rank over-read exceeds the allocation"
        );
        let down = matrix(&down_owned, s, pitch, down_cols)?;
        let up_owned = base.tensor::<bf16>(s, &up_name, up_rows * up_cols)?;
        let up = matrix(&up_owned, s, up_rows, up_cols)?;
        Ok(BlockLinear::LowRank {
            down,
            up,
            owned: vec![down_owned, up_owned],
        })
    }
}

pub(crate) struct BlockKernels {
    norm: crate::backend::gpu::CudaFunction,
    norm_f32: crate::backend::gpu::CudaFunction,
    #[cfg(test)]
    norm_modulate: crate::backend::gpu::CudaFunction,
    norm_modulate_f32: crate::backend::gpu::CudaFunction,
    rotary: crate::backend::gpu::CudaFunction,
    rotary_q: crate::backend::gpu::CudaFunction,
    rotary_kv: crate::backend::gpu::CudaFunction,
    swiglu: crate::backend::gpu::CudaFunction,
    #[cfg(test)]
    modulate: crate::backend::gpu::CudaFunction,
    #[cfg(test)]
    serial_norm_modulate: std::cell::Cell<bool>,
    gated_add: crate::backend::gpu::CudaFunction,
    gated_add_rms: crate::backend::gpu::CudaFunction,
    #[cfg(test)]
    gated_add_rms_raw: crate::backend::gpu::CudaFunction,
    residual: crate::backend::gpu::CudaFunction,
    norm_module: Arc<CudaModule>,
    modulate_module: Arc<CudaModule>,
    act_module: Arc<CudaModule>,
    rope_module: Arc<CudaModule>,
    fp16_store: bool,
    wide: Option<WideKernels>,
    stored_launch: std::sync::OnceLock<StoredLaunch>,
}

struct WideKernels {
    silu_mul_maxabs: crate::backend::gpu::CudaFunction,
    silu_pow2_alpha: crate::backend::gpu::CudaFunction,
    silu_mul_scaled: crate::backend::gpu::CudaFunction,
    rms_f32_bf16: crate::backend::gpu::CudaFunction,
    rms_f32_modulate: crate::backend::gpu::CudaFunction,
    #[cfg(feature = "cuda")]
    rms_f32_f32: crate::backend::gpu::CudaFunction,
    residual_f32: crate::backend::gpu::CudaFunction,
    gated_add_rms_f32: crate::backend::gpu::CudaFunction,
    row_gated_add_f32: crate::backend::gpu::CudaFunction,
}

impl BlockKernels {
    pub(crate) fn new(d: &Device) -> Result<Self> {
        let ctx = &d.ctx;
        let modulate_module = cubin::module(ctx, "modulate")?;
        let norm_module = cubin::module(ctx, "norm")?;
        let act_module = cubin::module(ctx, "act")?;
        let rope_module = cubin::module(ctx, "rope")?;
        let plain = norm_module.load_function("rms_norm_bf16")?;
        let norm_f32 = norm_module.load_function("rms_norm")?;
        #[cfg(test)]
        let norm_modulate = norm_module.load_function("rms_norm_modulate_bf16")?;
        let norm_modulate_f32 = norm_module.load_function("rms_norm_modulate")?;
        let active = |kernel: &crate::backend::gpu::CudaFunction| {
            kernel.occupancy_max_active_blocks_per_multiprocessor(HIDDEN_NORM_THREADS, 0, None)
        };
        let baseline = active(&plain)?;
        #[cfg(test)]
        let fused = active(&norm_modulate)?;
        let fused_f32 = active(&norm_modulate_f32)?;
        #[cfg(test)]
        ensure!(
            baseline > 0 && fused >= baseline,
            "rms_norm_modulate_bf16 occupancy {fused} below rms_norm_bf16 {baseline}"
        );
        ensure!(
            fused_f32 >= baseline,
            "rms_norm_modulate occupancy {fused_f32} below rms_norm_bf16 {baseline}"
        );
        let gated_add_rms = norm_module.load_function("gated_add_rms_norm_modulate")?;
        let gated_active = active(&gated_add_rms)?;
        ensure!(
            gated_active >= baseline,
            "gated_add_rms_norm_modulate occupancy {gated_active} below rms_norm_bf16 {baseline}"
        );
        let wide = if d.info.arch.fp16_stored_half() {
            Some(WideKernels {
                silu_mul_maxabs: act_module.load_function("silu_mul_maxabs")?,
                silu_pow2_alpha: act_module.load_function("silu_pow2_alpha")?,
                silu_mul_scaled: act_module.load_function("silu_mul_scaled")?,
                rms_f32_bf16: norm_module.load_function("rms_f32_bf16")?,
                rms_f32_modulate: norm_module.load_function("rms_f32_modulate")?,
                #[cfg(feature = "cuda")]
                rms_f32_f32: norm_module.load_function("rms_f32_f32")?,
                residual_f32: norm_module.load_function("residual_f32")?,
                gated_add_rms_f32: norm_module.load_function("gated_add_rms_f32")?,
                row_gated_add_f32: modulate_module.load_function("row_gated_add_f32")?,
            })
        } else {
            None
        };
        Ok(Self {
            norm: plain,
            norm_f32,
            #[cfg(test)]
            norm_modulate,
            norm_modulate_f32,
            residual: norm_module.load_function("residual")?,
            rotary: rope_module.load_function("rotary_prefix_kv")?,
            rotary_q: norm_module.load_function("rmsnorm_rotary_q")?,
            rotary_kv: norm_module.load_function("rmsnorm_rotary_kv")?,
            swiglu: act_module.load_function("silu_mul")?,
            #[cfg(test)]
            modulate: modulate_module.load_function("row_modulate")?,
            #[cfg(test)]
            serial_norm_modulate: std::cell::Cell::new(false),
            gated_add: modulate_module.load_function("row_gated_add")?,
            gated_add_rms,
            #[cfg(test)]
            gated_add_rms_raw: norm_module.load_function("gated_add_rms_norm_modulate_raw_var")?,
            norm_module,
            modulate_module,
            act_module,
            rope_module,
            fp16_store: d.info.arch.fp16_stored_half(),
            wide,
            stored_launch: std::sync::OnceLock::new(),
        })
    }

    fn stored_launch(
        &self,
        ctx: &std::sync::Arc<crate::backend::gpu::CudaContext>,
    ) -> Result<&StoredLaunch> {
        if let Some(launch) = self.stored_launch.get() {
            return Ok(launch);
        }
        let launch = StoredLaunch {
            upcast: cubin::module(ctx, "vision_ops")?.load_function("vision_upcast_f32")?,
            convrot: crate::convrot::load_convrot(ctx)?,
        };
        let _ = self.stored_launch.set(launch);
        self.stored_launch.get().context("stored launch")
    }
}

struct StoredLaunch {
    upcast: crate::backend::gpu::CudaFunction,
    convrot: crate::convrot::ConvrotFns,
}

/// Activations of one block forward over `rows` sequence rows.
pub(crate) struct BlockWork {
    rows: usize,
    rank: usize,
    chunk: usize,
    fixed_lora: bool,
    product: [[ProductKernel; 2]; FF_OUT + 1],
    rotate: [Option<RotatePlan>; FF_OUT + 1],
    rotate_fused_down: Option<RotatePlan>,
    qkv_product: ProductKernel,
    #[cfg(test)]
    repeat_ffn_input: bool,
    /// The previous live block already wrote this block's norm1 into `normed`.
    skip_norm1: bool,
    /// When set, `block_forward` copies the modulated norm2 rows out right
    /// after they are written (the FFN overwrites them otherwise).
    #[cfg(test)]
    keep_normed: bool,
    #[cfg(test)]
    normed_probe: Vec<bf16>,
    normed: CudaSlice<bf16>,
    /// Four 256-byte-aligned attention slots (`0=q_raw`, `1=k_raw`, `2=q`, `3=k`),
    /// each of length `attn_stride` elements; dead during FFN and aliased by `hidden` (and `gated` in `FullAlias`).
    attn_stride: usize,
    attention_kv: CudaSlice<bf16>,
    v_raw: CudaSlice<bf16>,
    lora: CudaSlice<bf16>,
    hidden: Tensor<bf16, 2>,
    gated: Tensor<bf16, 2>,
    ffn_hidden: Option<CudaSlice<bf16>>,
    ffn_gated: Option<CudaSlice<bf16>>,
    stored: Option<StoredScratch>,
    wide: Option<CudaSlice<f32>>,
    wide_launch: Option<WideResidual>,
}

/// F32 residual `x`, F32 GEMM output `out`, and the device scale triple.
#[derive(Clone, Copy)]
struct WideResidual {
    x: u64,
    out: u64,
    max_abs: u64,
    alpha: u64,
    beta: u64,
}

/// Convrot and low-rank scratch for one block forward. `codes` aliases `x`; `convrot` is absent when `k == 0`.
struct StoredScratch {
    convrot: Option<(CudaSlice<f32>, CudaSlice<f32>)>,
    mid: CudaSlice<bf16>,
    k: usize,
    rank: usize,
    mid_pitch: usize,
}

#[derive(Clone, Copy)]
struct StoredPtrs {
    x: u64,
    codes: u64,
    scales: u64,
    mid: u64,
    rows: usize,
    k: usize,
    rank: usize,
    product: ProductKernel,
    mid_pitch: usize,
    rotate: Option<RotatePlan>,
}

impl BlockWork {
    fn q_raw_offset(&self) -> usize {
        0
    }

    fn k_raw_offset(&self) -> usize {
        self.attn_stride
    }

    fn q_offset(&self) -> usize {
        2 * self.attn_stride
    }

    fn k_offset(&self) -> usize {
        3 * self.attn_stride
    }

    fn attn_ptr(&self, s: &Arc<CudaStream>, offset: usize) -> u64 {
        pointer(&self.attention_kv, s) + (offset * std::mem::size_of::<bf16>()) as u64
    }

    fn attn_rows_view(
        &self,
        s: &Arc<CudaStream>,
        offset: usize,
        rows: usize,
        width: usize,
    ) -> Result<Tensor<bf16, 2>> {
        rows_view(&self.attention_kv, s, offset, rows, width, width)
    }

    fn plan_rotation(&mut self, device: &Device, spec: &H3Spec) -> Result<()> {
        let Some((group, _)) = spec.int8_convrot.as_ref() else {
            return Ok(());
        };
        let group = usize::try_from(*group)?;
        let h = spec.hidden;
        let width = spec.heads * spec.head_dim;
        let plan_h = crate::convrot::derive_rotate_plan(device, h, group, false)?;
        let plan_w = crate::convrot::derive_rotate_plan(device, width, group, false)?;
        let plan_f_plain = crate::convrot::derive_rotate_plan(device, spec.ffn, group, false)?;
        let plan_f_silu = crate::convrot::derive_rotate_plan(device, spec.ffn, group, true)?;
        self.rotate[..OUT].fill(Some(plan_h));
        self.rotate[OUT] = Some(plan_w);
        self.rotate[FF_IN] = Some(plan_h);
        self.rotate[FF_OUT] = Some(plan_f_plain);
        self.rotate_fused_down = Some(plan_f_silu);
        Ok(())
    }

    /// Binds the fixed GEMM plans of every base and LoRA-A linear shape these rows run: q/k/v, out, the stacked
    /// q/k/v LoRA A and the out LoRA A over all rows; the two FFN projections and their LoRA A over full and tail
    /// chunks.
    pub(crate) fn prepare<const LORA: bool>(&self, blas: &Blas, spec: &H3Spec) -> Result<()> {
        let (h, width, f, r) = (spec.hidden, spec.heads * spec.head_dim, spec.ffn, self.rank);
        #[cfg(feature = "cuda")]
        let base_family = blas.bf16_row_family();
        #[cfg(not(feature = "cuda"))]
        let base_family = false;
        #[cfg(feature = "cuda")]
        if base_family {
            blas.bind_base_ffn_family(
                crate::backend::setup::LinearShape {
                    rows: FFN_CHUNK_ROWS,
                    output: 2 * f,
                    input: h,
                },
                false,
            )?;
            blas.bind_base_ffn_family(
                crate::backend::setup::LinearShape {
                    rows: FFN_CHUNK_ROWS,
                    output: h,
                    input: f,
                },
                true,
            )?;
        }
        let mut shapes = vec![(self.rows, width, h, false), (self.rows, h, width, false)];
        if LORA {
            shapes.extend([(self.rows, 3 * r, h, false), (self.rows, r, width, false)]);
        }
        for rows in [self.chunk, self.rows % self.chunk]
            .into_iter()
            .filter(|&n| n > 0)
        {
            shapes.extend([(rows, 2 * f, h, base_family), (rows, h, f, base_family)]);
            if LORA {
                shapes.extend([(rows, r, h, self.fixed_lora), (rows, r, f, self.fixed_lora)]);
                if self.fixed_lora {
                    shapes.extend([(rows, 2 * f, r, true), (rows, h, r, true)]);
                }
            }
        }
        for (rows, output, input, family) in shapes {
            let shape = crate::backend::setup::LinearShape {
                rows,
                output,
                input,
            };
            if family {
                blas.prepare_row_family(shape)?;
                blas.bind_workspace(blas.fixed_workspace(shape, true)?)?;
            } else {
                blas.prepare_fixed(
                    u32::try_from(rows)?,
                    u32::try_from(output)?,
                    u32::try_from(input)?,
                )?;
            }
        }
        if spec.is_hyperflow()? {
            self.prepare_low_rank(blas, spec)?;
        }
        Ok(())
    }

    fn prepare_low_rank(&self, blas: &Blas, spec: &H3Spec) -> Result<()> {
        let ranks = spec.lowrank_ranks.as_ref().context("HyperFlow rank set")?;
        for (name, &rank) in ranks {
            let suffix = name
                .split_once('.')
                .and_then(|(_, rest)| rest.split_once('.').map(|(_, suffix)| suffix))
                .with_context(|| format!("{name} low-rank suffix"))?;
            let width = spec.heads * spec.head_dim;
            let (out, input, ffn) = match suffix {
                "attn.to_q" | "attn.to_k" | "attn.to_v" => (width, spec.hidden, false),
                "attn.to_out.0" => (spec.hidden, width, false),
                "ff.net.0.proj" => (2 * spec.ffn, spec.hidden, true),
                "ff.net.2" => (spec.hidden, spec.ffn, true),
                _ => bail!("{name} is not a block linear"),
            };
            ensure!(rank > 0, "{name} low-rank 0");
            let pitch = crate::minimax_h3::stored_low_rank_pitch(rank);
            let mut row_sets = vec![self.rows];
            if ffn {
                row_sets = [self.chunk, self.rows % self.chunk]
                    .into_iter()
                    .filter(|&n| n > 0)
                    .collect();
            }
            for rows in row_sets {
                blas.prepare_fixed(
                    u32::try_from(rows)?,
                    u32::try_from(pitch)?,
                    u32::try_from(input)?,
                )?;
                if pitch == rank {
                    blas.prepare_fixed(
                        u32::try_from(rows)?,
                        u32::try_from(out)?,
                        u32::try_from(rank)?,
                    )?;
                } else {
                    blas.prepare_fixed_b_ld(
                        u32::try_from(rows)?,
                        u32::try_from(out)?,
                        u32::try_from(rank)?,
                        u32::try_from(pitch)?,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn ffn_cost<const LORA: bool>(
        &self,
        blas: &Blas,
        spec: &H3Spec,
        profile: &FfnBlockProfile,
        (chunk, storage, allocation): (usize, FfnStorage, usize),
        describe: bool,
    ) -> Result<FfnPlan> {
        let chunks = self.rows.div_ceil(chunk);
        let mut plan = FfnPlan {
            chunk,
            storage,
            allocation,
            workspace: 0,
            tensor_cost: profile.reload_seconds(chunks),
            launches: 0,
        };
        let (stored_s, stored_launches) =
            profile.stored_compute_seconds_and_launches(self.rows, chunk, spec);
        plan.tensor_cost += stored_s;
        if !profile.has_dense_ffn() {
            plan.launches = stored_launches;
            return Ok(plan);
        }
        #[cfg(feature = "cuda")]
        let base_family = blas.bf16_row_family();
        #[cfg(not(feature = "cuda"))]
        let base_family = false;
        let kept = profile.kept_blocks.max(1) as f64;
        let mut dense_flops = 0.0f64;
        for (rows, count) in [(chunk, self.rows / chunk), (self.rows % chunk, 1)] {
            if rows == 0 || count == 0 {
                continue;
            }
            let mut launches = 1;
            let shapes = [
                (2 * spec.ffn, spec.hidden, profile.dense_in_blocks),
                (spec.hidden, spec.ffn, profile.dense_out_blocks),
                (self.rank, spec.hidden, profile.dense_in_blocks),
                (self.rank, spec.ffn, profile.dense_out_blocks),
                (2 * spec.ffn, self.rank, profile.dense_in_blocks),
                (spec.hidden, self.rank, profile.dense_out_blocks),
            ];
            let counted = if LORA { shapes.len() } else { 2 };
            for (index, &(output, input, blocks)) in shapes[..counted].iter().enumerate() {
                if blocks == 0 {
                    continue;
                }
                let family = ffn_projection_family(base_family, index);
                let shape = crate::backend::setup::LinearShape {
                    rows,
                    output,
                    input,
                };
                let (wave_cost, reduction) = blas.fixed_plan_cost(shape, describe, family)?;
                dense_flops += (blocks as f64 / kept)
                    * 2.0
                    * rows as f64
                    * output as f64
                    * input as f64
                    * count as f64
                    * wave_cost;
                plan.workspace = plan.workspace.max(blas.fixed_workspace(shape, family)?);
                launches += 1 + reduction;
            }
            plan.launches += count * launches;
        }
        plan.tensor_cost += dense_flops / profile.peak_bf16_ops_s;
        Ok(plan)
    }

    fn ffn_choices<const LORA: bool>(
        &self,
        blas: &Blas,
        spec: &H3Spec,
        profile: &FfnBlockProfile,
        budget: usize,
    ) -> Result<Vec<FfnPlan>> {
        if !profile.has_dense_ffn() {
            return profile.stored_choices(
                (self.rows, self.chunk, self.attention_kv.len(), budget),
                spec,
            );
        }
        let mut choices = Vec::new();
        let attention_elems = self.attention_kv.len();
        for chunks in 1..=self.rows.div_ceil(self.chunk) {
            let chunk = self.rows.div_ceil(chunks);
            let tail = self.rows % chunk;
            if tail > 0 && tail <= crate::linear_plan::MAX_SKINNY_ROWS {
                continue;
            }
            let (storage, allocation) =
                FfnPlan::storage_for(chunk, self.chunk, attention_elems, spec.ffn)?;
            if allocation > budget {
                continue;
            }
            match self.ffn_cost::<LORA>(blas, spec, profile, (chunk, storage, allocation), false) {
                Ok(plan) => choices.push(plan),
                Err(error) if Blas::is_not_supported(&error) => {
                    if crate::backend::diagnostics_enabled() {
                        eprintln!(
                            "FFN_PLAN_REJECT rows={} chunk={chunk} storage={} error={error:#}",
                            self.rows,
                            storage.as_str()
                        );
                    }
                }
                Err(error) => {
                    return Err(error.context(format!("FFN plan rows={} chunk={chunk}", self.rows)));
                }
            }
        }
        ensure!(
            choices
                .iter()
                .any(|p| p.chunk == self.chunk && p.allocation == 0),
            "existing FFN plan missing from workspace choices"
        );
        Ok(choices)
    }

    fn bind_ffn<const LORA: bool>(
        &mut self,
        (s, blas): (&Arc<CudaStream>, &Blas),
        (spec, profile): (&H3Spec, &FfnBlockProfile),
        plan: FfnPlan,
        residual: (u64, usize),
    ) -> Result<()> {
        let allocation = match plan.storage {
            FfnStorage::FullAlias => 0,
            FfnStorage::HalfAlias => FfnPlan::gated_allocation(plan.chunk, spec.ffn)?,
            FfnStorage::Owned
                if plan.chunk == self.chunk
                    && self.ffn_hidden.is_some()
                    && self.ffn_gated.is_some() =>
            {
                0
            }
            FfnStorage::Owned => FfnPlan::allocation(plan.chunk, spec.ffn)?,
        };
        ensure!(
            plan.chunk >= self.chunk && plan.chunk <= self.rows && plan.allocation == allocation,
            "FFN binding differs from the counted allocation"
        );
        match plan.storage {
            FfnStorage::FullAlias => {
                let gated_elems = plan
                    .chunk
                    .checked_mul(spec.ffn)
                    .context("FFN gated elements")?;
                let gated_offset = self
                    .attention_kv
                    .len()
                    .checked_sub(gated_elems)
                    .context("FFN gated alias exceeds attention_kv")?
                    & !127usize;
                self.hidden = rows_view(
                    &self.attention_kv,
                    s,
                    0,
                    plan.chunk,
                    2 * spec.ffn,
                    2 * spec.ffn,
                )?;
                self.gated = rows_view(
                    &self.attention_kv,
                    s,
                    gated_offset,
                    plan.chunk,
                    spec.ffn,
                    spec.ffn,
                )?;
                self.ffn_hidden = None;
                self.ffn_gated = None;
            }
            FfnStorage::HalfAlias => {
                self.ffn_hidden = None;
                self.ffn_gated = None;
                self.hidden = rows_view(
                    &self.attention_kv,
                    s,
                    0,
                    plan.chunk,
                    2 * spec.ffn,
                    2 * spec.ffn,
                )?;
                let gated = s.alloc_zeros::<bf16>(plan.chunk * spec.ffn)?;
                self.gated = matrix(&gated, s, plan.chunk, spec.ffn)?;
                self.ffn_gated = Some(gated);
            }
            FfnStorage::Owned => {
                if plan.chunk != self.chunk || self.ffn_hidden.is_none() || self.ffn_gated.is_none()
                {
                    self.ffn_hidden = None;
                    self.ffn_gated = None;
                    let hidden = s.alloc_zeros::<bf16>(plan.chunk * 2 * spec.ffn)?;
                    let gated = s.alloc_zeros::<bf16>(plan.chunk * spec.ffn)?;
                    self.hidden = matrix(&hidden, s, plan.chunk, 2 * spec.ffn)?;
                    self.gated = matrix(&gated, s, plan.chunk, spec.ffn)?;
                    self.ffn_hidden = Some(hidden);
                    self.ffn_gated = Some(gated);
                }
            }
        }
        crate::backend::cuda::contracts::no_overlap(
            &self.hidden,
            &self.gated,
            "FFN hidden",
            "FFN gated",
        )?;
        let hidden = &self.hidden;
        let gated = &self.gated;
        let overlap = |name: &str, buffer: &CudaSlice<bf16>| -> Result<()> {
            let protected = matrix(buffer, s, 1, buffer.len())?;
            crate::backend::cuda::contracts::no_overlap(hidden, &protected, "FFN hidden", name)?;
            crate::backend::cuda::contracts::no_overlap(gated, &protected, "FFN gated", name)
        };
        overlap("normed", &self.normed)?;
        if LORA {
            overlap("LoRA", &self.lora)?;
        }
        if let Some(stored) = &self.stored {
            overlap("stored_mid", &stored.mid)?;
            if let Some((convrot, scales)) = &stored.convrot {
                let convrot_span = u64::try_from(
                    convrot
                        .len()
                        .checked_mul(std::mem::size_of::<f32>())
                        .context("convrot span bytes")?,
                )?;
                let convrot_view =
                    unsafe { Tensor::<u8, 1>::new(pointer(convrot, s), [1], [1], convrot_span)? };
                crate::backend::cuda::contracts::no_overlap(
                    hidden,
                    &convrot_view,
                    "FFN hidden",
                    "convrot",
                )?;
                crate::backend::cuda::contracts::no_overlap(
                    gated,
                    &convrot_view,
                    "FFN gated",
                    "convrot",
                )?;
                let scales_span = u64::try_from(
                    scales
                        .len()
                        .checked_mul(std::mem::size_of::<f32>())
                        .context("convrot scales span bytes")?,
                )?;
                let scales_view =
                    unsafe { Tensor::<u8, 1>::new(pointer(scales, s), [1], [1], scales_span)? };
                crate::backend::cuda::contracts::no_overlap(
                    hidden,
                    &scales_view,
                    "FFN hidden",
                    "convrot_scales",
                )?;
                crate::backend::cuda::contracts::no_overlap(
                    gated,
                    &scales_view,
                    "FFN gated",
                    "convrot_scales",
                )?;
            }
        }
        let protected =
            unsafe { Tensor::<u8, 1>::new(residual.0, [1], [1], u64::try_from(residual.1)?)? };
        crate::backend::cuda::contracts::no_overlap(
            &self.hidden,
            &protected,
            "FFN hidden",
            "residual",
        )?;
        crate::backend::cuda::contracts::no_overlap(
            &self.gated,
            &protected,
            "FFN gated",
            "residual",
        )?;
        self.chunk = plan.chunk;
        #[cfg(feature = "cuda")]
        if self.wide.is_some() {
            self.prepare_wide(blas, spec)?;
        }
        ensure!(
            self.hidden.ptr.is_multiple_of(256) && self.gated.ptr.is_multiple_of(256),
            "FFN view alignment"
        );
        self.fixed_lora = true;
        self.prepare::<LORA>(blas, spec)?;
        #[cfg(feature = "cuda")]
        let per_m_lower_wave = !blas.bf16_row_family();
        #[cfg(not(feature = "cuda"))]
        let per_m_lower_wave = true;
        if per_m_lower_wave && profile.has_dense_ffn() {
            for rows in [self.chunk, self.rows % self.chunk]
                .into_iter()
                .filter(|&rows| rows > 0)
            {
                blas.bind_lower_wave(crate::backend::setup::LinearShape {
                    rows,
                    output: spec.hidden,
                    input: spec.ffn,
                })?;
            }
        }
        if self.rows > FFN_CHUNK_ROWS && profile.has_dense_ffn() {
            self.ffn_cost::<LORA>(
                blas,
                spec,
                profile,
                (self.chunk, plan.storage, plan.allocation),
                true,
            )?;
        }
        Ok(())
    }

    pub(crate) fn new(
        s: &Arc<CudaStream>,
        spec: &H3Spec,
        rank: usize,
        rows: usize,
    ) -> Result<Self> {
        launch_extents(spec, rows)?;
        let width = spec.heads * spec.head_dim;
        let chunk = ffn_chunk(rows);
        let row_elems = rows.checked_mul(width).context("attention elements")?;
        let attn_stride = row_elems.next_multiple_of(128);
        let normed = s.alloc_zeros::<bf16>(rows * spec.hidden)?;
        let attention_kv = s.alloc_zeros::<bf16>(
            attn_stride
                .checked_mul(4)
                .context("attention_kv elements")?,
        )?;
        let v_raw = s.alloc_zeros::<bf16>(row_elems)?;
        let lora = s.alloc_zeros::<bf16>(rows * 3 * rank)?;
        let hidden = s.alloc_zeros::<bf16>(chunk * 2 * spec.ffn)?;
        let gated = s.alloc_zeros::<bf16>(chunk * spec.ffn)?;
        let hidden_view = matrix(&hidden, s, chunk, 2 * spec.ffn)?;
        let gated_view = matrix(&gated, s, chunk, spec.ffn)?;
        let stored = if let Some((k, low_rank)) = crate::minimax_h3::stored_scratch_extents(spec)? {
            let pitch = crate::minimax_h3::stored_low_rank_pitch(low_rank);
            let convrot = if k > 0 {
                let bytes = crate::minimax_h3::convrot_scratch_bytes(rows, k)?;
                let elems = usize::try_from(bytes / 4)?;
                Some((s.alloc_zeros::<f32>(elems)?, s.alloc_zeros::<f32>(rows)?))
            } else {
                None
            };
            Some(StoredScratch {
                convrot,
                mid: s.alloc_zeros::<bf16>(
                    rows.checked_mul(pitch).context("low-rank scratch rows")?,
                )?,
                k,
                rank: low_rank,
                mid_pitch: pitch,
            })
        } else {
            None
        };
        Ok(Self {
            rows,
            rank,
            chunk,
            #[cfg(test)]
            keep_normed: false,
            #[cfg(test)]
            normed_probe: Vec::new(),
            fixed_lora: false,
            product: [[ProductKernel::NFast; 2]; FF_OUT + 1],
            rotate: [None; FF_OUT + 1],
            rotate_fused_down: None,
            qkv_product: ProductKernel::NFast,
            #[cfg(test)]
            repeat_ffn_input: false,
            skip_norm1: false,
            normed,
            attn_stride,
            attention_kv,
            v_raw,
            lora,
            hidden: hidden_view,
            gated: gated_view,
            ffn_hidden: Some(hidden),
            ffn_gated: Some(gated),
            stored,
            wide: None,
            wide_launch: None,
        })
    }

    #[cfg(feature = "cuda")]
    fn prepare_wide(&self, blas: &Blas, spec: &H3Spec) -> Result<()> {
        ensure!(self.wide.is_some(), "sm75 F32 output buffer");
        let width = spec.heads * spec.head_dim;
        blas.prepare_wide_f32(self.rows, spec.hidden, width, false)?;
        for rows in [self.chunk, self.rows % self.chunk] {
            if rows > 0 {
                blas.prepare_wide_f32(rows, spec.hidden, spec.ffn, true)?;
            }
        }
        Ok(())
    }
}

/// Transformer blocks read AdaLN rows and rotate the first `6 * rope_freq_dim` channels of q and k; token refiner
/// blocks do neither and add both residuals unmodulated.
pub(crate) enum Conditioning<'a> {
    Modulated {
        rotary: &'a CudaSlice<bf16>,
        modulation: &'a Modulation<'a>,
    },
    Plain,
}

/// Block modulation: `entries` rows of `6 * hidden` (shift, scale, gate of attention, then of the FFN) starting
/// `offset` elements into `table`, and the entry of every sequence row.
pub(crate) struct Modulation<'a> {
    pub table: &'a CudaSlice<bf16>,
    pub offset: usize,
    pub entries: u32,
    pub index: &'a CudaSlice<u32>,
}

fn pointer<T>(b: &CudaSlice<T>, s: &Arc<CudaStream>) -> u64 {
    b.device_ptr(s).0
}

fn rows_view<T: crate::backend::gpu::DeviceRepr + Copy>(
    b: &CudaSlice<T>,
    s: &Arc<CudaStream>,
    offset: usize,
    rows: usize,
    width: usize,
    pitch: usize,
) -> Result<Tensor<T, 2>> {
    view(
        b,
        s,
        offset,
        [u32::try_from(rows)?, u32::try_from(width)?],
        [pitch as u64, 1],
    )
}

/// Stream, BLAS, kernels, geometry and LoRA scale shared by every block launch.
pub(crate) struct BlockContext<'a> {
    pub s: &'a Arc<CudaStream>,
    pub blas: &'a Blas,
    pub kernels: &'a BlockKernels,
    pub spec: &'a H3Spec,
    pub lora_scale: f32,
}

/// `y += lora_scale * (x * a^T) * b^T`; the intermediate row pitch is `rank`.
fn lora_pair(
    c: &BlockContext<'_>,
    x: Tensor<bf16, 2>,
    (a, b): (&CudaSlice<bf16>, &CudaSlice<bf16>),
    work: &mut CudaSlice<bf16>,
    y: Tensor<bf16, 2>,
    fixed: bool,
) -> Result<()> {
    let input = x.shape[1] as usize;
    let output = y.shape[1] as usize;
    let rows = x.shape[0] as usize;
    ensure!(a.len().is_multiple_of(input), "LoRA-A extent");
    let rank = a.len() / input;
    let aw = matrix(a, c.s, rank, input)?;
    let mut ay = TensorMut(rows_view(work, c.s, 0, rows, rank, rank)?);
    if fixed {
        c.blas.linear_row_family(aw, x, &mut ay, 1.0, 0.0)?;
    } else {
        c.blas.linear_typed(
            crate::op_contract::ExecutionPhase::Prefill,
            crate::backend::cuda::linear::LinearWeightRef::Bf16(aw),
            x,
            &mut ay,
        )?;
    }
    let bw = matrix(b, c.s, output, rank)?;
    let bx = rows_view(work, c.s, 0, rows, rank, rank)?;
    let mut by = TensorMut(y);
    if fixed {
        c.blas.linear_row_family(bw, bx, &mut by, c.lora_scale, 1.0)
    } else {
        c.blas.linear_accumulate(bw, bx, &mut by, c.lora_scale)
    }
}

fn stored_ptrs(s: &Arc<CudaStream>, work: &BlockWork) -> Option<StoredPtrs> {
    let scratch = work.stored.as_ref()?;
    let (x, scales) = match scratch.convrot.as_ref() {
        Some((x, scales)) => (pointer(x, s), pointer(scales, s)),
        None => (0, 0),
    };
    Some(StoredPtrs {
        x,
        codes: x,
        scales,
        mid: pointer(&scratch.mid, s),
        rows: work.rows,
        k: scratch.k,
        rank: scratch.rank,
        product: ProductKernel::NFast,
        mid_pitch: scratch.mid_pitch,
        rotate: None,
    })
}

fn resident_span<T>(owned: &CudaSlice<T>, s: &Arc<CudaStream>, view: &Tensor<T, 2>) -> Result<()> {
    let base = pointer(owned, s);
    let bytes = u64::try_from(owned.len())?
        .checked_mul(std::mem::size_of::<T>() as u64)
        .context("resident factor bytes")?;
    let end = base.checked_add(bytes).context("resident factor bytes")?;
    let stop = view
        .ptr
        .checked_add(view.span_bytes)
        .context("resident factor span")?;
    ensure!(
        view.ptr >= base && stop <= end,
        "resident factor leaves its allocation"
    );
    Ok(())
}

impl BlockLinear {
    /// A resident factor's view addresses the allocation in `owned`.
    fn retain_resident(&self, s: &Arc<CudaStream>) -> Result<()> {
        match self {
            BlockLinear::Dense {
                weight,
                owned: Some(slice),
            } => resident_span(slice, s, weight),
            BlockLinear::Dense { owned: None, .. } => Ok(()),
            BlockLinear::Int8 {
                qweight,
                owned: Some(slice),
                ..
            } => resident_span(slice, s, qweight),
            BlockLinear::Int8 { owned: None, .. } => Ok(()),
            BlockLinear::LowRank { down, up, owned } if owned.len() == 2 => {
                resident_span(&owned[0], s, down)?;
                resident_span(&owned[1], s, up)
            }
            BlockLinear::LowRank { owned, .. } => {
                ensure!(owned.is_empty(), "low-rank resident factors");
                Ok(())
            }
        }
    }
}

fn apply_linear(
    c: &BlockContext<'_>,
    linear: &BlockLinear,
    x: Tensor<bf16, 2>,
    y: Tensor<bf16, 2>,
    scratch: Option<StoredPtrs>,
) -> Result<()> {
    match linear {
        BlockLinear::Dense { weight, .. } => c.blas.linear_typed(
            crate::op_contract::ExecutionPhase::Prefill,
            crate::backend::cuda::linear::LinearWeightRef::Bf16(*weight),
            x,
            &mut TensorMut(y),
        ),
        BlockLinear::Int8 {
            qweight,
            wscale,
            group,
            ..
        } => apply_int8(c, (*qweight, wscale.tensor, *group), x, y, scratch, false),
        BlockLinear::LowRank { down, up, .. } => apply_low_rank(c, *down, *up, x, y, scratch),
    }
}

fn apply_int8(
    c: &BlockContext<'_>,
    (qweight, wscale, group): (Tensor<i8, 2>, Tensor<f32, 1>, u32),
    x: Tensor<bf16, 2>,
    y: Tensor<bf16, 2>,
    scratch: Option<StoredPtrs>,
    fuse_silu: bool,
) -> Result<()> {
    let ptrs = scratch.context("stored linear without scratch")?;
    let rows = x.shape[0] as usize;
    let k = qweight.shape[1] as usize;
    let n = y.shape[1] as usize;
    ensure!(
        qweight.shape == [u32::try_from(n)?, u32::try_from(k)?]
            && wscale.shape == [u32::try_from(n)?]
            && x.shape[1] as usize == k * (1 + usize::from(fuse_silu))
            && y.shape[0] as usize == rows
            && rows <= ptrs.rows
            && k <= ptrs.k,
        "convrot shape"
    );
    if fuse_silu {
        ensure!(
            rows >= crate::convrot::TENSOR_CORE_ROWS
                && x.stride == [u64::from(x.shape[1]), 1]
                && k.is_multiple_of(8),
            "fused ConvRot input extent"
        );
        crate::backend::cuda::contracts::no_overlap(&x, &y, "gate/up", "ConvRot output")?;
    }
    let launch = c.kernels.stored_launch(c.s.context())?;
    // fwht_quantize reads bf16. linear reads the upcast f32.
    let x_ptr = if rows >= crate::convrot::TENSOR_CORE_ROWS {
        x.ptr
    } else {
        let count = rows * k;
        unsafe {
            c.s.launch_builder(&launch.upcast)
                .arg(&x.ptr)
                .arg(&ptrs.x)
                .arg(&u32::try_from(count)?)
                .launch(flat(count))?;
        }
        ptrs.x
    };
    crate::convrot::launch_device(
        c.s,
        &launch.convrot,
        &crate::convrot::ConvrotArgs {
            x: x_ptr,
            qweight: qweight.ptr,
            wscale: wscale.ptr,
            y: y.ptr,
            codes: ptrs.codes,
            scales: ptrs.scales,
            rows: i32::try_from(rows)?,
            k: i32::try_from(k)?,
            n: i32::try_from(n)?,
            group: i32::try_from(group)?,
            product: ptrs.product,
            fuse_silu,
            rotate: ptrs.rotate,
        },
    )
}

fn int8_linear(linear: &BlockLinear) -> Option<(Tensor<i8, 2>, Tensor<f32, 1>, u32)> {
    match linear {
        BlockLinear::Int8 {
            qweight,
            wscale,
            group,
            ..
        } => Some((*qweight, wscale.tensor, *group)),
        _ => None,
    }
}

/// Int8 Q, K, and V at or above [`crate::convrot::TENSOR_CORE_ROWS`] share one rotate-quant of the bf16 norm.
fn apply_shared_qkv(
    c: &BlockContext<'_>,
    w: &BlockWeights,
    work: &BlockWork,
    scratch: Option<StoredPtrs>,
) -> Result<bool> {
    let Some(q) = int8_linear(&w.linears[Q]) else {
        return Ok(false);
    };
    let Some(k) = int8_linear(&w.linears[K]) else {
        return Ok(false);
    };
    let Some(v) = int8_linear(&w.linears[V]) else {
        return Ok(false);
    };
    let rows = work.rows;
    if rows < crate::convrot::TENSOR_CORE_ROWS {
        return Ok(false);
    }
    ensure!(
        q.0.shape[1] == k.0.shape[1] && k.0.shape[1] == v.0.shape[1] && q.2 == k.2 && k.2 == v.2,
        "convrot shared activation"
    );
    let ptrs = scratch.context("stored linear without scratch")?;
    let h = c.spec.hidden;
    let width = c.spec.heads * c.spec.head_dim;
    let kdim = usize::try_from(q.0.shape[1])?;
    let n = usize::try_from(q.0.shape[0])?;
    ensure!(
        k.0.shape[0] == q.0.shape[0]
            && v.0.shape[0] == q.0.shape[0]
            && kdim == h
            && n == width
            && q.1.shape[0] == q.0.shape[0]
            && k.1.shape[0] == k.0.shape[0]
            && v.1.shape[0] == v.0.shape[0]
            && rows <= ptrs.rows
            && kdim <= ptrs.k,
        "convrot shape"
    );
    let launch = c.kernels.stored_launch(c.s.context())?;
    let x = rows_view(&work.normed, c.s, 0, rows, h, h)?;
    let group = i32::try_from(q.2)?;
    let rows_i = i32::try_from(rows)?;
    let k_i = i32::try_from(kdim)?;
    crate::convrot::launch_rotate_quant(
        c.s,
        &launch.convrot,
        &crate::convrot::ConvrotArgs {
            x: x.ptr,
            qweight: 0,
            wscale: 0,
            y: 0,
            codes: ptrs.codes,
            scales: ptrs.scales,
            rows: rows_i,
            k: k_i,
            n: 0,
            group,
            product: ProductKernel::NFast,
            fuse_silu: false,
            rotate: work.rotate[Q],
        },
    )?;
    for ((qweight, wscale, _), y) in [
        (
            (q.0, q.1, q.2),
            work.attn_rows_view(c.s, work.q_raw_offset(), rows, width)?,
        ),
        (
            (k.0, k.1, k.2),
            work.attn_rows_view(c.s, work.k_raw_offset(), rows, width)?,
        ),
        (
            (v.0, v.1, v.2),
            rows_view(&work.v_raw, c.s, 0, rows, width, width)?,
        ),
    ] {
        crate::convrot::launch_product(
            c.s,
            &launch.convrot,
            &crate::convrot::ConvrotArgs {
                x: ptrs.x,
                qweight: qweight.ptr,
                wscale: wscale.ptr,
                y: y.ptr,
                codes: ptrs.codes,
                scales: ptrs.scales,
                rows: rows_i,
                k: k_i,
                n: i32::try_from(n)?,
                group,
                product: work.qkv_product,
                fuse_silu: false,
                rotate: None,
            },
        )?;
    }
    Ok(true)
}

fn apply_low_rank(
    c: &BlockContext<'_>,
    down: Tensor<bf16, 2>,
    up: Tensor<bf16, 2>,
    x: Tensor<bf16, 2>,
    y: Tensor<bf16, 2>,
    scratch: Option<StoredPtrs>,
) -> Result<()> {
    let ptrs = scratch.context("stored linear without scratch")?;
    let rows = x.shape[0] as usize;
    let k = x.shape[1] as usize;
    let n = y.shape[1] as usize;
    let rank = up.shape[1] as usize;
    let pitch = down.shape[0] as usize;
    ensure!(
        pitch == crate::minimax_h3::stored_low_rank_pitch(rank)
            && down.shape[1] as usize == k
            && up.shape[0] as usize == n
            && y.shape[0] as usize == rows
            && rows <= ptrs.rows
            && rank > 0
            && rank <= ptrs.rank
            && pitch <= ptrs.mid_pitch,
        "low-rank shape"
    );
    let span = |cols: usize| -> Result<u64> {
        u64::try_from(rows)?
            .checked_mul(u64::try_from(cols)?)
            .and_then(|elements| elements.checked_mul(2))
            .context("low-rank scratch bytes")
    };
    let mid = unsafe {
        Tensor::new(
            ptrs.mid,
            [u32::try_from(rows)?, u32::try_from(pitch)?],
            [u64::try_from(pitch)?, 1],
            span(pitch)?,
        )?
    };
    c.blas.linear_typed(
        crate::op_contract::ExecutionPhase::Prefill,
        crate::backend::cuda::linear::LinearWeightRef::Bf16(down),
        x,
        &mut TensorMut(mid),
    )?;
    let up_x = if pitch == rank {
        mid
    } else {
        unsafe {
            Tensor::new(
                ptrs.mid,
                [u32::try_from(rows)?, u32::try_from(rank)?],
                [u64::try_from(pitch)?, 1],
                span(pitch)?,
            )?
        }
    };
    if pitch == rank {
        c.blas.linear_typed(
            crate::op_contract::ExecutionPhase::Prefill,
            crate::backend::cuda::linear::LinearWeightRef::Bf16(up),
            up_x,
            &mut TensorMut(y),
        )
    } else {
        c.blas.linear_bf16_b_ld(up, up_x, &mut TensorMut(y), pitch)
    }
}

fn f32_matrix(ptr: u64, rows: usize, cols: usize) -> Result<Tensor<f32, 2>> {
    let bytes = (rows as u64)
        .checked_mul(cols as u64)
        .and_then(|n| n.checked_mul(4))
        .context("F32 view bytes")?;
    unsafe {
        Tensor::new(
            ptr,
            [u32::try_from(rows)?, u32::try_from(cols)?],
            [u64::try_from(cols)?, 1],
            bytes,
        )
    }
}

fn wide_dense(
    c: &BlockContext<'_>,
    linear: &BlockLinear,
    x: Tensor<bf16, 2>,
    y: Tensor<f32, 2>,
    device_scale: Option<(u64, u64)>,
) -> Result<()> {
    let weight = match linear {
        BlockLinear::Dense { weight, .. } => *weight,
        BlockLinear::Int8 { .. } => bail!("sm75 F32 residual has no int8 down"),
        BlockLinear::LowRank { .. } => bail!("sm75 F32 residual requires a dense projection"),
    };
    #[cfg(feature = "cuda")]
    {
        match device_scale {
            None => c.blas.linear_wide_f32(weight, x, &mut TensorMut(y)),
            Some((alpha, beta)) => {
                c.blas
                    .linear_wide_f32_device(weight, x, &mut TensorMut(y), alpha, beta)
            }
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (c, weight, x, y, device_scale);
        bail!("sm75 F32 residual is CUDA-only");
    }
}

/// One MiniMax-H3 transformer or token refiner block over `x [rows, hidden]` in place, BF16. The `LORA` monomorph
/// applies LoRA online at `c.lora_scale`; the other monomorph launches no LoRA GEMM. A modulated block's `rotary`
/// is `[rows, 6 * rope_freq_dim]` from `rotary_table`. A dropped block returns `x`.
pub(crate) fn block_forward<const LORA: bool>(
    c: &BlockContext<'_>,
    flash: &mut Flash,
    w: &BlockWeights,
    conditioning: &Conditioning<'_>,
    x: &mut CudaSlice<bf16>,
    work: &mut BlockWork,
) -> Result<()> {
    block_forward_tail::<LORA>(c, flash, w, conditioning, x, work, None)
}

fn block_forward_tail<const LORA: bool>(
    c: &BlockContext<'_>,
    flash: &mut Flash,
    w: &BlockWeights,
    conditioning: &Conditioning<'_>,
    x: &mut CudaSlice<bf16>,
    work: &mut BlockWork,
    tail: Option<NormTail>,
) -> Result<()> {
    let (s, blas, kernels, spec, lora_scale) = (c.s, c.blas, c.kernels, c.spec, c.lora_scale);
    let rows = work.rows;
    let (h, width, r) = (spec.hidden, spec.heads * spec.head_dim, w.rank);
    let (rotary_width, rotary_table, modulation) = match conditioning {
        Conditioning::Modulated { rotary, modulation } => {
            ensure!(
                rotary.len() == rows * 6 * spec.rope_freq_dim && modulation.index.len() == rows,
                "conditioning extents differ from the work rows"
            );
            ensure!(
                modulation.offset + modulation.entries as usize * 6 * h <= modulation.table.len(),
                "modulation table extent"
            );
            (6 * spec.rope_freq_dim, pointer(rotary, s), Some(modulation))
        }
        Conditioning::Plain => (0, work.attn_ptr(s, work.q_offset()), None),
    };
    let wide = work.wide_launch;
    if LORA && wide.is_some() {
        bail!("sm75 F32 residual has no LoRA down");
    }
    if wide.is_none() {
        ensure!(x.len() == rows * h, "block rows differ from the work rows");
    }
    if w.dropped {
        return Ok(());
    }
    let skip_norm1 = std::mem::replace(&mut work.skip_norm1, false);
    #[cfg(test)]
    let serial_norm = kernels.serial_norm_modulate.get();
    #[cfg(not(test))]
    let serial_norm = false;
    let stride = 6 * h;
    let (table, index, entries) = match modulation {
        Some(m) => (
            pointer(m.table, s) + 2 * m.offset as u64,
            pointer(m.index, s),
            m.entries,
        ),
        None => (0, 0, 0),
    };
    let chunk = |c: usize| table + (2 * c * h) as u64;
    let rows_i = i32::try_from(rows)?;
    let row_grid = LaunchConfig {
        grid_dim: (u32::try_from(rows)?, u32::try_from(h.div_ceil(256))?, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let normed = pointer(&work.normed, s);
    let xp = match wide {
        Some(wide) => wide.x,
        None => pointer(x, s),
    };
    let y_out = wide.map(|wide| wide.out).unwrap_or(normed);
    let hidden_norm = |weight: &VectorWeight<bf16>, shift: usize, scale: usize| -> Result<()> {
        let n = NormRows {
            input: xp,
            weight: weight.tensor.ptr,
            output: normed,
            rows,
            dim: h,
            threads: HIDDEN_NORM_THREADS,
            eps: spec.norm_eps,
        };
        if modulation.is_some() {
            let m = ModulateRows {
                data: normed,
                shift: chunk(shift),
                scale: chunk(scale),
                index,
                rows,
                dim: h,
                stride,
                entries,
            };
            if wide.is_some() {
                kernels.rms_wide_mod(s, n, m)
            } else {
                kernels.rms_norm_modulate_f32(s, n, m)
            }
        } else if wide.is_some() {
            kernels.rms_wide(s, n)
        } else {
            kernels.rms_norm_f32(s, n)
        }
    };
    let gated_add = |residual: u64, update: u64, gate: usize| -> Result<()> {
        if wide.is_some() {
            let kernel = kernels.wide_kernels()?.row_gated_add_f32.clone();
            unsafe {
                s.launch_builder(&kernel)
                    .arg(&residual)
                    .arg(&update)
                    .arg(&chunk(gate))
                    .arg(&index)
                    .arg(&rows_i)
                    .arg(&i32::try_from(h)?)
                    .arg(&(stride as u64))
                    .arg(&entries)
                    .launch(row_grid)?;
            }
            return Ok(());
        }
        kernels.prepare_fp16_store(s, &kernels.modulate_module)?;
        unsafe {
            s.launch_builder(&kernels.gated_add)
                .arg(&residual)
                .arg(&update)
                .arg(&chunk(gate))
                .arg(&index)
                .arg(&rows_i)
                .arg(&i32::try_from(h)?)
                .arg(&(stride as u64))
                .arg(&entries)
                .launch(row_grid)?;
        }
        kernels.finish_fp16_store(s, &kernels.modulate_module, "gated_add")
    };
    let residual = |residual: u64, update: u64| -> Result<()> {
        if wide.is_some() {
            return kernels.residual_wide(s, residual, update, rows * h);
        }
        kernels.prepare_fp16_store(s, &kernels.norm_module)?;
        unsafe {
            s.launch_builder(&kernels.residual)
                .arg(&residual)
                .arg(&update)
                .arg(&i32::try_from(rows * h)?)
                .launch(flat(rows * h / 8))?;
        }
        kernels.finish_fp16_store(s, &kernels.norm_module, "residual")
    };
    let scratch = stored_ptrs(s, work);
    let base = |index: usize, x: Tensor<bf16, 2>, y: Tensor<bf16, 2>| -> Result<()> {
        let scratch = scratch.map(|mut ptrs| {
            ptrs.product = work.product[index][0];
            ptrs.rotate = work.rotate[index];
            ptrs
        });
        apply_linear(c, &w.linears[index], x, y, scratch)
    };
    if skip_norm1 {
        ensure!(
            modulation.is_some(),
            "skipped norm1 on an unmodulated block"
        );
    } else {
        hidden_norm(&w.norm1, 0, 1)?;
    }
    if !apply_shared_qkv(c, w, work, scratch)? {
        for (index, out) in [
            (Q, work.attn_rows_view(s, work.q_raw_offset(), rows, width)?),
            (K, work.attn_rows_view(s, work.k_raw_offset(), rows, width)?),
            (V, rows_view(&work.v_raw, s, 0, rows, width, width)?),
        ] {
            base(index, rows_view(&work.normed, s, 0, rows, h, h)?, out)?;
        }
    }
    if LORA {
        blas.linear_typed(
            crate::op_contract::ExecutionPhase::Prefill,
            crate::backend::cuda::linear::LinearWeightRef::Bf16(matrix(&w.qkv_a, s, 3 * r, h)?),
            rows_view(&work.normed, s, 0, rows, h, h)?,
            &mut TensorMut(rows_view(&work.lora, s, 0, rows, 3 * r, 3 * r)?),
        )?;
        for (i, (b, out)) in [
            (
                &w.q_b,
                work.attn_rows_view(s, work.q_raw_offset(), rows, width)?,
            ),
            (
                &w.k_b,
                work.attn_rows_view(s, work.k_raw_offset(), rows, width)?,
            ),
            (&w.v_b, matrix(&work.v_raw, s, rows, width)?),
        ]
        .into_iter()
        .enumerate()
        {
            blas.linear_accumulate(
                matrix(b, s, width, r)?,
                rows_view(&work.lora, s, i * r, rows, r, 3 * r)?,
                &mut TensorMut(out),
                lora_scale,
            )?;
        }
    }
    let head_rows = rows * spec.heads;
    let qk_rope_cfg = LaunchConfig {
        grid_dim: (u32::try_from(head_rows.div_ceil(QK_ROPE_WARPS))?, 1, 1),
        block_dim: (QK_ROPE_THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    let q_raw_ptr = work.attn_ptr(s, work.q_raw_offset());
    let k_raw_ptr = work.attn_ptr(s, work.k_raw_offset());
    let q_ptr = work.attn_ptr(s, work.q_offset());
    let k_ptr = work.attn_ptr(s, work.k_offset());
    kernels.prepare_fp16_store(s, &kernels.norm_module)?;
    unsafe {
        s.launch_builder(&kernels.rotary_q)
            .arg(&q_raw_ptr)
            .arg(&w.norm_q.tensor.ptr)
            .arg(&q_ptr)
            .arg(&rotary_table)
            .arg(&0i32)
            .arg(&rows_i)
            .arg(&i32::try_from(spec.heads)?)
            .arg(&i32::try_from(spec.head_dim)?)
            .arg(&i32::try_from(rotary_width)?)
            .arg(&rows_i)
            .arg(&spec.qk_norm_eps)
            .launch(qk_rope_cfg)?;
    }
    kernels.finish_fp16_store(s, &kernels.norm_module, "q")?;
    kernels.prepare_fp16_store(s, &kernels.norm_module)?;
    unsafe {
        s.launch_builder(&kernels.rotary_kv)
            .arg(&k_raw_ptr)
            .arg(&w.norm_k.tensor.ptr)
            .arg(&pointer(&work.v_raw, s))
            .arg(&k_ptr)
            .arg(&q_raw_ptr)
            .arg(&rotary_table)
            .arg(&0i32)
            .arg(&rows_i)
            .arg(&i32::try_from(spec.heads)?)
            .arg(&i32::try_from(spec.head_dim)?)
            .arg(&i32::try_from(rotary_width)?)
            .arg(&rows_i)
            .arg(&spec.qk_norm_eps)
            .launch(qk_rope_cfg)?;
    }
    kernels.finish_fp16_store(s, &kernels.norm_module, "k")?;
    let flash_offsets = [work.q_offset(), work.k_offset(), work.q_raw_offset(), 0];
    flash.run_masked_with_offsets(
        crate::backend::cuda::flash::Query {
            q: &work.attention_kv,
            q_row_stride: width,
            k: &work.attention_kv,
            v: &work.attention_kv,
            out: &mut work.v_raw,
            shape: Shape {
                rows,
                start: 0,
                q_heads: spec.heads,
                kv_heads: spec.heads,
                capacity: rows,
                head_dim: spec.head_dim,
                causal: false,
                window_left: None,
            },
            keys: rows,
            prefix: None,
            image_blocks: None,
        },
        flash_offsets,
    )?;
    if let Some(wide) = wide {
        wide_dense(
            c,
            &w.linears[OUT],
            rows_view(&work.v_raw, s, 0, rows, width, width)?,
            f32_matrix(wide.out, rows, h)?,
            None,
        )?;
    } else {
        base(
            OUT,
            rows_view(&work.v_raw, s, 0, rows, width, width)?,
            rows_view(&work.normed, s, 0, rows, h, h)?,
        )?;
    }
    if LORA {
        lora_pair(
            c,
            rows_view(&work.v_raw, s, 0, rows, width, width)?,
            (&w.out_a, &w.out_b),
            &mut work.lora,
            rows_view(&work.normed, s, 0, rows, h, h)?,
            false,
        )?;
    }
    let fuse_norm = |gate_chunk: usize, tail: NormTail| -> Result<()> {
        let add = GatedAddRms {
            x: xp,
            y: y_out,
            gate: chunk(gate_chunk),
            gate_index: index,
            gate_stride: stride,
            gate_entries: entries,
            weight: tail.weight,
            output: normed,
            shift: tail.shift,
            scale: tail.scale,
            norm_index: tail.index,
            norm_stride: tail.stride,
            norm_entries: tail.entries,
            rows,
            dim: h,
            eps: tail.eps,
        };
        if wide.is_some() {
            kernels.gated_add_rms_wide(s, &add)
        } else {
            kernels.gated_add_rms(s, &add)
        }
    };
    if modulation.is_some() && !serial_norm {
        fuse_norm(
            2,
            NormTail {
                weight: w.norm2.tensor.ptr,
                shift: chunk(3),
                scale: chunk(4),
                index,
                stride,
                entries,
                eps: spec.norm_eps,
                arms_norm1: false,
            },
        )?;
    } else if modulation.is_some() {
        gated_add(xp, y_out, 2)?;
        hidden_norm(&w.norm2, 3, 4)?;
    } else {
        residual(xp, y_out)?;
        hidden_norm(&w.norm2, 3, 4)?;
    }
    #[cfg(test)]
    if work.keep_normed {
        work.normed_probe = s.clone_dtoh(&work.normed)?;
    }
    ffn_forward::<false, LORA>(c, w, work, scratch)?;
    if let Some(tail) = tail.filter(|_| modulation.is_some() && !serial_norm) {
        let arms_norm1 = tail.arms_norm1;
        fuse_norm(5, tail)?;
        work.skip_norm1 = arms_norm1;
    } else if modulation.is_some() {
        gated_add(xp, y_out, 5)?;
    } else {
        residual(xp, y_out)?;
    }
    Ok(())
}

/// FFN rows overwrite their input after the gated projection; scratch is reused between chunks.
fn ffn_forward<const SHIFT_INPUT: bool, const LORA: bool>(
    c: &BlockContext<'_>,
    w: &BlockWeights,
    work: &mut BlockWork,
    scratch: Option<StoredPtrs>,
) -> Result<()> {
    let (s, h, f, rows) = (c.s, c.spec.hidden, c.spec.ffn, work.rows);
    let chunk = work.chunk;
    let products = &work.product;
    let rotate = work.rotate;
    let rotate_fused_down = work.rotate_fused_down;
    let wide = work.wide_launch;
    let fused_down = if !LORA && !SHIFT_INPUT {
        int8_linear(&w.linears[FF_OUT])
    } else {
        None
    };
    if wide.is_some() && fused_down.is_some() {
        bail!("sm75 F32 residual has no int8 down");
    }
    if LORA && wide.is_some() {
        bail!("sm75 F32 residual has no LoRA down");
    }
    let base = |index: usize, x: Tensor<bf16, 2>, y: Tensor<bf16, 2>| -> Result<()> {
        let scratch = scratch.map(|mut ptrs| {
            let tail = usize::from(x.shape[0] as usize != chunk);
            ptrs.product = products[index][tail];
            ptrs.rotate = rotate[index];
            ptrs
        });
        #[cfg(feature = "cuda")]
        if let BlockLinear::Dense { weight, .. } = &w.linears[index]
            && wide.is_none()
            && c.blas.bf16_row_family()
        {
            return c
                .blas
                .linear_row_family(*weight, x, &mut TensorMut(y), 1.0, 0.0);
        }
        apply_linear(c, &w.linears[index], x, y, scratch)
    };
    for start in (0..rows).step_by(chunk) {
        let n = chunk.min(rows - start);
        let input_start = start;
        #[cfg(test)]
        let input_start = if work.repeat_ffn_input {
            0
        } else {
            input_start
        };
        base(
            FF_IN,
            rows_view(&work.normed, s, input_start * h, n, h, h)?,
            work.hidden.prefix_rows(u32::try_from(n)?)?,
        )?;
        if LORA {
            lora_pair(
                c,
                rows_view(&work.normed, s, input_start * h, n, h, h)?,
                (&w.in_a, &w.in_b),
                &mut work.lora,
                work.hidden.prefix_rows(u32::try_from(n)?)?,
                work.fixed_lora,
            )?;
        }
        let output = rows_view(&work.normed, s, start * h, n, h, h)?;
        if let Some(weights) = fused_down
            && n >= crate::convrot::TENSOR_CORE_ROWS
        {
            let scratch = scratch.map(|mut ptrs| {
                let tail = usize::from(n != chunk);
                ptrs.product = products[FF_OUT][tail];
                ptrs.rotate = rotate_fused_down;
                ptrs
            });
            apply_int8(
                c,
                weights,
                work.hidden.prefix_rows(u32::try_from(n)?)?,
                output,
                scratch,
                true,
            )?;
            continue;
        }
        let hidden = work.hidden.ptr + if SHIFT_INPUT { 256 } else { 0 };
        let gated = work.gated.ptr;
        if let Some(scale) = wide {
            c.kernels.swiglu_scaled(s, scale, hidden, gated, n, f)?;
            let y = f32_matrix(scale.out + (start * h * 4) as u64, n, h)?;
            wide_dense(
                c,
                &w.linears[FF_OUT],
                work.gated.prefix_rows(u32::try_from(n)?)?,
                y,
                Some((scale.alpha, scale.beta)),
            )?;
            continue;
        }
        let cfg = ops::silu_mul_grid(n, f, hidden, gated)?;
        c.kernels.prepare_fp16_store(s, &c.kernels.act_module)?;
        unsafe {
            s.launch_builder(&c.kernels.swiglu)
                .arg(&hidden)
                .arg(&gated)
                .arg(&i32::try_from(n)?)
                .arg(&i32::try_from(f)?)
                .arg(&3i32)
                .launch(cfg)?;
        }
        c.kernels
            .finish_fp16_store(s, &c.kernels.act_module, "ffn")?;
        base(FF_OUT, work.gated.prefix_rows(u32::try_from(n)?)?, output)?;
        if LORA {
            lora_pair(
                c,
                work.gated.prefix_rows(u32::try_from(n)?)?,
                (&w.ffo_a, &w.ffo_b),
                &mut work.lora,
                rows_view(&work.normed, s, start * h, n, h, h)?,
                work.fixed_lora,
            )?;
        }
    }
    Ok(())
}

/// One RMSNorm launch: `rows` rows of `dim` elements, one block of `threads` per row.
struct NormRows {
    input: u64,
    weight: u64,
    output: u64,
    rows: usize,
    dim: usize,
    threads: u32,
    eps: f32,
}

/// Gated residual plus the RMSNorm that reads the stored BF16 row. `output` may alias `y`.
struct GatedAddRms {
    x: u64,
    y: u64,
    gate: u64,
    gate_index: u64,
    gate_stride: usize,
    gate_entries: u32,
    weight: u64,
    output: u64,
    shift: u64,
    scale: u64,
    norm_index: u64,
    norm_stride: usize,
    norm_entries: u32,
    rows: usize,
    dim: usize,
    eps: f32,
}

/// Norm applied to the gated residual: the next live block's norm1, or `norm_out` on the last live block.
#[derive(Clone, Copy)]
struct NormTail {
    weight: u64,
    shift: u64,
    scale: u64,
    index: u64,
    stride: usize,
    entries: u32,
    eps: f32,
    arms_norm1: bool,
}

struct Scale2Sources {
    hidden: usize,
    block_rows: usize,
    pairs: u32,
    timesteps: u32,
    norm_eps: f32,
    final_eps: f32,
    table: u64,
    block_table_len: usize,
    norm_out_weight: u64,
    norm_out_table: u64,
    norm_table_len: usize,
    row_pairs: u64,
    row_timesteps: u64,
}

/// One `row_modulate` launch over dense `[rows, dim]` data with table rows of `stride` elements.
struct ModulateRows {
    data: u64,
    shift: u64,
    scale: u64,
    index: u64,
    rows: usize,
    dim: usize,
    stride: usize,
    entries: u32,
}

// Only FP16-store targets (CUDA below sm80) define ff_fp16_store_fault in kernels.
pub(super) fn prepare_fp16_store_at(
    fp16_store: bool,
    s: &Arc<CudaStream>,
    module: &Arc<CudaModule>,
) -> Result<()> {
    if !fp16_store {
        return Ok(());
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (s, module);
        bail!("FP16 store check requires CUDA");
    }
    #[cfg(feature = "cuda")]
    {
        let mut symbol = module.get_global("ff_fp16_store_fault", s)?;
        ensure!(
            symbol.len() == 4,
            "ff_fp16_store_fault is {} bytes",
            symbol.len()
        );
        s.memcpy_htod(&[0u8; 4], &mut symbol)?;
        Ok(())
    }
}

pub(super) fn finish_fp16_store_at(
    fp16_store: bool,
    s: &Arc<CudaStream>,
    module: &Arc<CudaModule>,
    tensor: &str,
) -> Result<()> {
    if !fp16_store {
        return Ok(());
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (s, module, tensor);
        bail!("FP16 store check requires CUDA");
    }
    #[cfg(feature = "cuda")]
    {
        let mut symbol = module.get_global("ff_fp16_store_fault", s)?;
        ensure!(
            symbol.len() == 4,
            "ff_fp16_store_fault is {} bytes",
            symbol.len()
        );
        let bytes = s.clone_dtoh(&symbol)?;
        s.memcpy_htod(&[0u8; 4], &mut symbol)?;
        ensure!(
            bytes == [0u8; 4],
            "FP16 store of {tensor} is non-finite or above 65504"
        );
        Ok(())
    }
}

impl BlockKernels {
    fn prepare_fp16_store(&self, s: &Arc<CudaStream>, module: &Arc<CudaModule>) -> Result<()> {
        prepare_fp16_store_at(self.fp16_store, s, module)
    }

    fn finish_fp16_store(
        &self,
        s: &Arc<CudaStream>,
        module: &Arc<CudaModule>,
        tensor: &str,
    ) -> Result<()> {
        finish_fp16_store_at(self.fp16_store, s, module, tensor)
    }

    #[cfg(test)]
    fn rms_norm_modulate(&self, s: &Arc<CudaStream>, n: NormRows, m: ModulateRows) -> Result<()> {
        self.prepare_norm_modulate(&n, &m)?;
        self.launch_norm_modulate(s, &self.norm_modulate, &n, &m)
    }

    /// Weight multiplies in f32. The modulate stores keep the four BF16 rounds.
    /// The test-only serial flag swaps the fused launch for the separate
    /// f32 norm and row modulation, so the identity gates compare distinct
    /// paths.
    fn rms_norm_modulate_f32(
        &self,
        s: &Arc<CudaStream>,
        n: NormRows,
        m: ModulateRows,
    ) -> Result<()> {
        self.prepare_norm_modulate(&n, &m)?;
        #[cfg(test)]
        if self.serial_norm_modulate.get() {
            self.rms_norm_f32(s, n)?;
            return self.row_modulate(s, m);
        }
        self.launch_norm_modulate(s, &self.norm_modulate_f32, &n, &m)
    }

    fn prepare_norm_modulate(&self, n: &NormRows, m: &ModulateRows) -> Result<()> {
        ensure!(
            n.rows == m.rows && n.dim == m.dim && n.output == m.data,
            "RMSNorm modulation output extent"
        );
        ensure!(
            n.rows > 0
                && n.dim > 0
                && n.dim.is_multiple_of(8)
                && n.threads == HIDDEN_NORM_THREADS
                && n.dim / 8 <= n.threads as usize
                && m.stride >= n.dim
                && m.entries > 0
                && m.index != 0
                && m.index.is_multiple_of(4),
            "RMSNorm modulation launch extent"
        );
        for p in [n.input, n.weight, n.output, m.shift, m.scale] {
            ensure!(
                p != 0 && p.is_multiple_of(16),
                "RMSNorm modulation alignment"
            );
        }
        n.rows
            .checked_mul(n.dim)
            .context("RMSNorm element extent overflow")?;
        m.stride
            .checked_mul(m.entries as usize)
            .context("modulation table extent overflow")?;
        Ok(())
    }

    fn launch_norm_modulate(
        &self,
        s: &Arc<CudaStream>,
        kernel: &crate::backend::gpu::CudaFunction,
        n: &NormRows,
        m: &ModulateRows,
    ) -> Result<()> {
        self.prepare_fp16_store(s, &self.norm_module)?;
        unsafe {
            s.launch_builder(kernel)
                .arg(&n.input)
                .arg(&n.weight)
                .arg(&n.output)
                .arg(&m.shift)
                .arg(&m.scale)
                .arg(&m.index)
                .arg(&i32::try_from(n.rows)?)
                .arg(&i32::try_from(n.dim)?)
                .arg(&n.eps)
                .arg(&(m.stride as u64))
                .arg(&m.entries)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(n.rows)?, 1, 1),
                    block_dim: (n.threads, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        self.finish_fp16_store(s, &self.norm_module, "rms_norm_modulate")
    }

    fn gated_add_rms(&self, s: &Arc<CudaStream>, g: &GatedAddRms) -> Result<()> {
        self.launch_gated_add_rms(s, &self.gated_add_rms, g)
    }

    #[cfg(test)]
    fn gated_add_rms_raw(&self, s: &Arc<CudaStream>, g: &GatedAddRms) -> Result<()> {
        self.launch_gated_add_rms(s, &self.gated_add_rms_raw, g)
    }

    fn launch_gated_add_rms(
        &self,
        s: &Arc<CudaStream>,
        kernel: &crate::backend::gpu::CudaFunction,
        g: &GatedAddRms,
    ) -> Result<()> {
        ensure!(
            g.rows > 0
                && g.dim > 0
                && g.dim.is_multiple_of(8)
                && g.dim / 8 <= HIDDEN_NORM_THREADS as usize
                && g.gate_stride >= g.dim
                && g.norm_stride >= g.dim
                && g.gate_stride.is_multiple_of(8)
                && g.norm_stride.is_multiple_of(8)
                && g.gate_entries > 0
                && g.norm_entries > 0
                && g.gate_index != 0
                && g.norm_index != 0
                && g.gate_index.is_multiple_of(4)
                && g.norm_index.is_multiple_of(4)
                && g.x != g.y
                && g.x != g.output,
            "gated RMSNorm launch extent"
        );
        for p in [g.x, g.y, g.gate, g.weight, g.output, g.shift, g.scale] {
            ensure!(p != 0 && p.is_multiple_of(16), "gated RMSNorm alignment");
        }
        g.rows
            .checked_mul(g.dim)
            .context("gated RMSNorm element extent overflow")?;
        g.gate_stride
            .checked_mul(g.gate_entries as usize)
            .context("gate table extent overflow")?;
        g.norm_stride
            .checked_mul(g.norm_entries as usize)
            .context("norm table extent overflow")?;
        let rows = i32::try_from(g.rows)?;
        let dim = i32::try_from(g.dim)?;
        self.prepare_fp16_store(s, &self.norm_module)?;
        unsafe {
            s.launch_builder(kernel)
                .arg(&g.x)
                .arg(&g.y)
                .arg(&g.gate)
                .arg(&g.gate_index)
                .arg(&(g.gate_stride as u64))
                .arg(&g.gate_entries)
                .arg(&g.weight)
                .arg(&g.output)
                .arg(&g.shift)
                .arg(&g.scale)
                .arg(&g.norm_index)
                .arg(&(g.norm_stride as u64))
                .arg(&g.norm_entries)
                .arg(&rows)
                .arg(&dim)
                .arg(&g.eps)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(g.rows)?, 1, 1),
                    block_dim: (HIDDEN_NORM_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        self.finish_fp16_store(s, &self.norm_module, "gated_residual")
    }

    fn rms_norm(&self, s: &Arc<CudaStream>, n: NormRows) -> Result<()> {
        self.launch_rms_norm(s, &self.norm, n)
    }

    /// Weight multiplies in f32 and the store rounds once.
    fn rms_norm_f32(&self, s: &Arc<CudaStream>, n: NormRows) -> Result<()> {
        self.launch_rms_norm(s, &self.norm_f32, n)
    }

    fn launch_rms_norm(
        &self,
        s: &Arc<CudaStream>,
        kernel: &crate::backend::gpu::CudaFunction,
        n: NormRows,
    ) -> Result<()> {
        self.prepare_fp16_store(s, &self.norm_module)?;
        unsafe {
            s.launch_builder(kernel)
                .arg(&n.input)
                .arg(&n.weight)
                .arg(&n.output)
                .arg(&i32::try_from(n.rows)?)
                .arg(&i32::try_from(n.dim)?)
                .arg(&n.eps)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(n.rows)?, 1, 1),
                    block_dim: (n.threads, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        self.finish_fp16_store(s, &self.norm_module, "rms_norm")
    }

    fn wide_kernels(&self) -> Result<&WideKernels> {
        self.wide.as_ref().context("sm75 wide kernels")
    }

    fn rms_wide(&self, s: &Arc<CudaStream>, n: NormRows) -> Result<()> {
        let kernel = self.wide_kernels()?.rms_f32_bf16.clone();
        self.launch_rms_norm(s, &kernel, n)
    }

    fn rms_wide_mod(&self, s: &Arc<CudaStream>, n: NormRows, m: ModulateRows) -> Result<()> {
        self.prepare_norm_modulate(&n, &m)?;
        let kernel = self.wide_kernels()?.rms_f32_modulate.clone();
        self.launch_norm_modulate(s, &kernel, &n, &m)
    }

    #[cfg(feature = "cuda")]
    fn rms_f32_store(&self, s: &Arc<CudaStream>, n: NormRows) -> Result<()> {
        let kernel = self.wide_kernels()?.rms_f32_f32.clone();
        ensure!(
            n.rows > 0 && n.dim > 0 && n.dim.is_multiple_of(8) && n.threads == HIDDEN_NORM_THREADS,
            "F32 RMSNorm launch extent"
        );
        for p in [n.input, n.weight, n.output] {
            ensure!(p != 0 && p.is_multiple_of(16), "F32 RMSNorm alignment");
        }
        unsafe {
            s.launch_builder(&kernel)
                .arg(&n.input)
                .arg(&n.weight)
                .arg(&n.output)
                .arg(&i32::try_from(n.rows)?)
                .arg(&i32::try_from(n.dim)?)
                .arg(&n.eps)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(n.rows)?, 1, 1),
                    block_dim: (n.threads, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    fn gated_add_rms_wide(&self, s: &Arc<CudaStream>, g: &GatedAddRms) -> Result<()> {
        let kernel = self.wide_kernels()?.gated_add_rms_f32.clone();
        self.launch_gated_add_rms(s, &kernel, g)
    }

    fn residual_wide(&self, s: &Arc<CudaStream>, x: u64, y: u64, n: usize) -> Result<()> {
        ensure!(
            n > 0 && n.is_multiple_of(4) && x != 0 && y != 0 && x != y,
            "F32 residual launch extent"
        );
        ensure!(
            x.is_multiple_of(16) && y.is_multiple_of(16),
            "F32 residual alignment"
        );
        let count = i32::try_from(n)?;
        let kernel = self.wide_kernels()?.residual_f32.clone();
        unsafe {
            s.launch_builder(&kernel)
                .arg(&x)
                .arg(&y)
                .arg(&count)
                .launch(flat(n / 4))?;
        }
        Ok(())
    }

    fn swiglu_scaled(
        &self,
        s: &Arc<CudaStream>,
        wide: WideResidual,
        gu: u64,
        y: u64,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        unsafe { crate::backend::cuda::copy::memset_bytes(wide.max_abs, 0, 4, s) }?;
        let cfg = ops::silu_mul_grid(rows, dim, gu, y)?;
        let rows_i = i32::try_from(rows)?;
        let dim_i = i32::try_from(dim)?;
        let maxabs = self.wide_kernels()?.silu_mul_maxabs.clone();
        let alpha_k = self.wide_kernels()?.silu_pow2_alpha.clone();
        unsafe {
            s.launch_builder(&maxabs)
                .arg(&gu)
                .arg(&wide.max_abs)
                .arg(&rows_i)
                .arg(&dim_i)
                .launch(cfg)?;
            s.launch_builder(&alpha_k)
                .arg(&wide.max_abs)
                .arg(&wide.alpha)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        self.prepare_fp16_store(s, &self.act_module)?;
        let scaled = self.wide_kernels()?.silu_mul_scaled.clone();
        unsafe {
            s.launch_builder(&scaled)
                .arg(&gu)
                .arg(&y)
                .arg(&wide.alpha)
                .arg(&rows_i)
                .arg(&dim_i)
                .launch(cfg)?;
        }
        self.finish_fp16_store(s, &self.act_module, "ffn")
    }

    #[cfg(test)]
    fn row_modulate(&self, s: &Arc<CudaStream>, m: ModulateRows) -> Result<()> {
        unsafe {
            s.launch_builder(&self.modulate)
                .arg(&m.data)
                .arg(&m.shift)
                .arg(&m.scale)
                .arg(&m.index)
                .arg(&m.data)
                .arg(&i32::try_from(m.rows)?)
                .arg(&i32::try_from(m.dim)?)
                .arg(&(m.stride as u64))
                .arg(&m.entries)
                .launch(LaunchConfig {
                    grid_dim: (
                        u32::try_from(m.rows)?,
                        u32::try_from(m.dim.div_ceil(256))?,
                        1,
                    ),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }
}

/// `[text | conditioning video | audio | generated video]` row ranges of a packed layout.
#[derive(Clone, Copy)]
struct Ranges {
    text: usize,
    condition: usize,
    audio_start: usize,
    audio: usize,
    video_start: usize,
    rows: usize,
}

impl Ranges {
    fn of(layout: &crate::minimax_h3::PackedLayout) -> Result<Self> {
        let text = layout.text_indices.len();
        let condition = layout.condition_video_rows;
        let audio = layout.audio_indices.len();
        let audio_start = text + condition;
        let video_start = audio_start + audio;
        let rows = layout.rows();
        ensure!(
            layout
                .text_indices
                .iter()
                .enumerate()
                .all(|(i, &r)| r as usize == i)
                && layout
                    .audio_indices
                    .iter()
                    .enumerate()
                    .all(|(i, &r)| r as usize == audio_start + i)
                && layout.video_indices.iter().enumerate().all(|(i, &r)| {
                    r as usize
                        == if i < condition {
                            text + i
                        } else {
                            video_start + i - condition
                        }
                }),
            "packed layout is not [text | conditions | audio | video]"
        );
        Ok(Self {
            text,
            condition,
            audio_start,
            audio,
            video_start,
            rows,
        })
    }
}

/// Teacher-forced inputs of one evaluation: patchified video rows `[video rows, 96]` (conditioning first) and audio
/// rows `[audio rows, 32]` in F32, text states `[text rows, text_dim]` in BF16, and each sequence row's AdaLN pair and
/// timestep from `AdalnPlan`.
pub(crate) struct StepInputs<'a> {
    pub video: &'a CudaSlice<f32>,
    pub audio: &'a CudaSlice<f32>,
    pub text: &'a CudaSlice<bf16>,
    pub row_pairs: &'a CudaSlice<u32>,
    pub row_timesteps: &'a CudaSlice<u32>,
}

/// Transformer-block placement: `Derived` from the sensed VRAM and host budgets; the gates also force `Streamed` (no
/// block resident: two device slots, host tier from the sensed host budget, rest disk) and `StreamedDisk` (every block
/// from disk).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Placement {
    Derived,
    #[cfg(test)]
    Streamed,
    #[cfg(test)]
    StreamedDisk,
}

#[cfg(test)]
impl Placement {
    /// `FF_H3_PLACEMENT` = `derived`, `streamed` or `streamed-disk`.
    pub(crate) fn from_env() -> Result<Self> {
        match std::env::var("FF_H3_PLACEMENT").as_deref() {
            Ok("derived") => Ok(Self::Derived),
            Ok("streamed") => Ok(Self::Streamed),
            Ok("streamed-disk") => Ok(Self::StreamedDisk),
            other => anyhow::bail!(
                "FF_H3_PLACEMENT must be derived, streamed or streamed-disk: {other:?}"
            ),
        }
    }
}

/// `rows` sequence rows keep every launch of the block path inside its index type: `rotary_prefix_kv` indexes
/// `rows * 2 * heads * head_dim` elements and `residual` `rows * hidden` elements in i32, the q/k norm
/// (`rms_norm_bf16`, or `rms_norm` on a HyperFlow modulated block) runs `rows * heads` rows in i32, and
/// `vision_upcast_f32` / `vision_bias_f32` take u32 counts of `rows * hidden`.
fn launch_extents(spec: &H3Spec, rows: usize) -> Result<()> {
    let limit = i32::MAX as usize;
    for (kernel, per_row) in [
        ("rotary_prefix_kv", 2 * spec.heads * spec.head_dim),
        ("residual", spec.hidden),
        ("rms_norm_bf16", spec.heads),
    ] {
        let extent = rows
            .checked_mul(per_row)
            .with_context(|| format!("{kernel} extent of {rows} rows overflows"))?;
        ensure!(
            extent <= limit,
            "{rows} sequence rows give {kernel} {extent} indices, above its i32 limit {limit} (at most {} rows)",
            limit / per_row
        );
    }
    ensure!(
        rows * spec.hidden <= u32::MAX as usize,
        "{rows} sequence rows exceed the u32 counts of vision_upcast_f32 / vision_bias_f32"
    );
    Ok(())
}

/// `vision_affine_cast_bf16` of `count` F32 values at `source` to BF16 at `target`; `count == 0` (the conditioning
/// rows of a layout with no keyframe anchors, the `t2va` workflow) launches nothing.
fn cast_rows(
    s: &Arc<CudaStream>,
    kernel: &crate::backend::gpu::CudaFunction,
    source: u64,
    target: u64,
    count: usize,
    fp16_store: bool,
    module: &Arc<CudaModule>,
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    prepare_fp16_store_at(fp16_store, s, module)?;
    unsafe {
        s.launch_builder(kernel)
            .arg(&source)
            .arg(&target)
            .arg(&(count as u64))
            .arg(&0f32)
            .arg(&1f32)
            .launch(flat(count))?;
    }
    finish_fp16_store_at(fp16_store, s, module, "affine")
}

/// `y [rows, n] = x [rows, k] * w^T + b` in F32 on rows starting at element `x_offset` of `x`.
fn projection(
    s: &Arc<CudaStream>,
    blas: &Blas,
    bias: &CudaFunction,
    [w, b]: &[CudaSlice<f32>; 2],
    (x, x_offset): (&CudaSlice<f32>, usize),
    (y, rows): (&CudaSlice<f32>, usize),
) -> Result<()> {
    let (n, k) = (b.len(), w.len() / b.len());
    blas.linear_f32(
        view(
            w,
            s,
            0,
            [u32::try_from(n)?, u32::try_from(k)?],
            [k as u64, 1],
        )?,
        view(
            x,
            s,
            x_offset,
            [u32::try_from(rows)?, u32::try_from(k)?],
            [k as u64, 1],
        )?,
        &mut TensorMut(view(
            y,
            s,
            0,
            [u32::try_from(rows)?, u32::try_from(n)?],
            [n as u64, 1],
        )?),
    )?;
    let out = pointer(y, s);
    unsafe {
        s.launch_builder(bias)
            .arg(&out)
            .arg(&pointer(b, s))
            .arg(&out)
            .arg(&u32::try_from(rows)?)
            .arg(&u32::try_from(n)?)
            .launch(flat(rows * n))?;
    }
    Ok(())
}

/// Rounds `count` F32 values to BF16 sequence rows starting at element `target` of the hidden state.
fn round_into(
    s: &Arc<CudaStream>,
    kernel: &CudaFunction,
    hidden: &CudaSlice<bf16>,
    source: u64,
    target: usize,
    count: usize,
    store: (bool, &Arc<CudaModule>),
) -> Result<()> {
    cast_rows(
        s,
        kernel,
        source,
        pointer(hidden, s) + 2 * target as u64,
        count,
        store.0,
        store.1,
    )
}

/// Widens `count` BF16 values starting at element `source` of `normed` into the F32 scratch.
fn upcast_from(
    s: &Arc<CudaStream>,
    kernel: &CudaFunction,
    normed: &CudaSlice<bf16>,
    scratch: &CudaSlice<f32>,
    source: usize,
    count: usize,
    store: (bool, &Arc<CudaModule>),
) -> Result<()> {
    let (fp16_store, module) = store;
    prepare_fp16_store_at(fp16_store, s, module)?;
    unsafe {
        s.launch_builder(kernel)
            .arg(&(pointer(normed, s) + 2 * source as u64))
            .arg(&pointer(scratch, s))
            .arg(&u32::try_from(count)?)
            .launch(flat(count))?;
    }
    finish_fp16_store_at(fp16_store, s, module, "upcast")
}

const DISK_READ_SCHEMA: u32 = 3;

/// Measured aggregate direct-read rate per candidate worker count, persisted for one shard
/// directory of one device: a volume over drives of different speed gives every directory
/// its own rate.
#[derive(serde::Serialize, serde::Deserialize)]
struct DiskReadWorkers {
    schema: u32,
    st_dev: u64,
    st_ino: u64,
    probe_bytes: usize,
    rates: [f64; 4],
    workers: usize,
}

/// The smallest candidate whose rate reaches 90% of the best measured rate.
fn pick_disk_workers(rates: &[f64; 4]) -> Result<usize> {
    let best = rates.iter().copied().fold(f64::NAN, f64::max).max(0.0);
    ensure!(
        rates.iter().all(|rate| rate.is_finite() && *rate > 0.0) && best > 0.0,
        "disk read rates {rates:?}"
    );
    let picked = rates
        .iter()
        .position(|rate| *rate >= 0.9 * best)
        .context("disk read rates hold no candidate")?;
    Ok(READER_COUNTS[picked])
}

/// Process-wide first calibration (probe bytes, rate at the picked count, count):
/// seeded from the persisted calibration of the shard directory where a runtime dir is
/// known, otherwise measured at first need.
static DENSE_SUPPLY_WORKERS: std::sync::OnceLock<(usize, f64, usize)> = std::sync::OnceLock::new();

/// Seeds [`dense_supply_workers`] from the persisted calibration of `dir`'s shard directory,
/// measuring when no cache holds. Returns the probe bytes, the rate at the picked
/// count, and the count.
pub(in crate::backend::cuda) fn seed_dense_supply_workers(
    dir: &Path,
    manifest: &TensorManifest,
    runtime: &Path,
) -> Result<(usize, f64, usize)> {
    if let Some(picked) = DENSE_SUPPLY_WORKERS.get() {
        return Ok(*picked);
    }
    let picked = disk_reader_calibration(dir, manifest, Some(runtime))?;
    let _ = DENSE_SUPPLY_WORKERS.set(picked);
    Ok(picked)
}

pub(in crate::backend::cuda) fn dense_supply_workers(
    dir: &Path,
    manifest: &TensorManifest,
) -> Result<usize> {
    if let Some(&(_, _, workers)) = DENSE_SUPPLY_WORKERS.get() {
        return Ok(workers);
    }
    let picked = disk_reader_calibration(dir, manifest, None)?;
    let _ = DENSE_SUPPLY_WORKERS.set(picked);
    Ok(picked.2)
}

/// Sample tensors of the calibration probe: one request per largest reader candidate, so
/// every candidate runs its own reader count. Largest first and round-robin over the shards,
/// taking the size classes in order 4 to 64 MiB, at most 128 MiB, at most 1 MiB. A manifest
/// with fewer sample tensors repeats them.
fn disk_read_samples(manifest: &TensorManifest) -> Result<Vec<(&str, &TensorEntry)>> {
    let mut classes: [BTreeMap<&str, Vec<(&str, &TensorEntry)>>; 3] = Default::default();
    for (name, entry) in &manifest.entries {
        if !entry.load || entry.bytes == 0 {
            continue;
        }
        let class = if (4 << 20..=64 << 20).contains(&entry.bytes) {
            0
        } else if entry.bytes <= (128 << 20) {
            1
        } else if entry.bytes <= (1 << 20) {
            2
        } else {
            continue;
        };
        classes[class]
            .entry(entry.shard.as_str())
            .or_default()
            .push((name.as_str(), entry));
    }
    for entries in classes.iter_mut().flat_map(BTreeMap::values_mut) {
        entries.sort_by_key(|&(name, entry)| (std::cmp::Reverse(entry.bytes), name));
    }
    let count = READER_COUNTS[READER_COUNTS.len() - 1];
    let mut samples = Vec::with_capacity(count);
    for class in classes.iter().filter(|class| !class.is_empty()) {
        let shards: Vec<&Vec<_>> = class.values().collect();
        for round in 0..shards
            .iter()
            .map(|entries| entries.len())
            .max()
            .unwrap_or(0)
        {
            for entries in &shards {
                if samples.len() < count
                    && let Some(&sample) = entries.get(round)
                {
                    samples.push(sample);
                }
            }
        }
        if samples.len() == count {
            break;
        }
    }
    ensure!(
        !samples.is_empty(),
        "resident disk rate needs a published conditioner read sample"
    );
    let distinct = samples.len();
    for index in distinct..count {
        samples.push(samples[index % distinct]);
    }
    Ok(samples)
}

/// The dense-streaming worker count for `dir`'s text shards: each candidate's aggregate rate
/// through the fill reader over the same samples, picked by [`pick_disk_workers`]. Under
/// `runtime` the count comes from the calibration persisted for the shard directory's device
/// and inode when that file holds one, and is measured and persisted otherwise. Returns the
/// probe bytes, the rate at the picked count, and the count.
fn disk_reader_calibration(
    dir: &Path,
    manifest: &TensorManifest,
    runtime: Option<&Path>,
) -> Result<(usize, f64, usize)> {
    use std::os::unix::fs::MetadataExt;
    let metadata = std::fs::metadata(dir)?;
    let (st_dev, st_ino) = (metadata.dev(), metadata.ino());
    if let Some(runtime) = runtime {
        std::fs::create_dir_all(runtime)
            .with_context(|| format!("create runtime directory {}", runtime.display()))?;
    }
    let path = runtime.map(|runtime| {
        runtime.join(format!(
            "disk-read-workers-v{DISK_READ_SCHEMA}-{st_dev}-{st_ino}.json"
        ))
    });
    if let Some(path) = path.as_ref()
        && let Ok(bytes) = std::fs::read(path)
    {
        let cache: DiskReadWorkers = serde_json::from_slice(&bytes)
            .with_context(|| format!("read disk read calibration {}", path.display()))?;
        ensure!(
            cache.schema == DISK_READ_SCHEMA && cache.st_dev == st_dev && cache.st_ino == st_ino,
            "disk read calibration directory mismatch {}",
            path.display()
        );
        let workers = pick_disk_workers(&cache.rates)?;
        ensure!(
            workers == cache.workers,
            "disk read calibration worker mismatch {}",
            path.display()
        );
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"disk_read_calibration": {"st_dev": st_dev, "st_ino": st_ino,
                    "workers": cache.workers, "rates_bytes_per_second": cache.rates,
                    "probe_bytes": cache.probe_bytes, "cached": true}})
            );
        }
        let rate = cache.rates[READER_COUNTS
            .iter()
            .position(|&workers| workers == cache.workers)
            .expect("persisted worker is a candidate")];
        return Ok((cache.probe_bytes, rate, cache.workers));
    }
    let samples = disk_read_samples(manifest)?;
    let mut bufs: Vec<_> = samples
        .iter()
        .map(|(_, entry)| vec![0u8; entry.bytes])
        .collect();
    let probe_bytes = bufs.iter().map(Vec::len).sum::<usize>();
    // The rate probe reads raw published bytes; the FP16 rewrite is a consumer-side
    // transform after the slot fill, so it does not gate on fp16_weights here.
    let mut source = Source::new(dir, manifest, false);
    let mut rates = [0f64; 4];
    for (index, &workers) in READER_COUNTS.iter().enumerate() {
        let mut requests = samples
            .iter()
            .zip(&mut bufs)
            .map(|(&(name, entry), buf)| DirectRead {
                name,
                entry,
                dest: buf.as_mut_ptr(),
                dest_len: buf.len(),
                cast: FillCast::Raw,
            })
            .collect::<Vec<_>>();
        ensure!(
            requests.len() >= workers,
            "disk read calibration holds {} samples for {workers} readers",
            requests.len()
        );
        let began = std::time::Instant::now();
        source.reader.read_many_direct(&mut requests, workers)?;
        let seconds = began.elapsed().as_secs_f64();
        ensure!(
            seconds.is_finite() && seconds > 0.0,
            "invalid resident I1 fill duration"
        );
        rates[index] = probe_bytes as f64 / seconds;
    }
    let workers = pick_disk_workers(&rates)?;
    let cache = DiskReadWorkers {
        schema: DISK_READ_SCHEMA,
        st_dev,
        st_ino,
        probe_bytes,
        rates,
        workers,
    };
    if let Some(path) = &path {
        super::super::closure::write_cache(path, &cache)?;
    }
    if crate::backend::diagnostics_enabled() {
        eprintln!(
            "{}",
            serde_json::json!({"disk_read_calibration": {"st_dev": st_dev, "st_ino": st_ino,
                "workers": workers, "rates_bytes_per_second": rates,
                "probe_bytes": probe_bytes, "requests": samples.len(), "cached": false}})
        );
    }
    let rate = rates[READER_COUNTS
        .iter()
        .position(|&candidate| candidate == workers)
        .expect("picked worker is a candidate")];
    Ok((probe_bytes, rate, workers))
}

/// The shards a stage loads: name, size and modification time.
type ShardSet = Vec<(String, u64, (i64, i32))>;

/// Measured read rate of the shards one stage loads, kept under runtime with their file set and
/// measured again at every setup: a stage is priced by the files it reads, where the calibration
/// of the reader count reads the first directory only. Behind a record of the same shards a slow
/// class once recorded is kept, at a bound that only goes down.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
struct StageRead {
    schema: u32,
    st_dev: u64,
    st_ino: u64,
    /// The shards the stage loads: name, size and modification time.
    files: ShardSet,
    /// Windows planned and windows read over the probe's passes; they differ when a pass stopped
    /// at its limit.
    windows: usize,
    read: usize,
    /// Payload bytes a second of every window the stage's readers read together.
    aggregate: f64,
    /// The slow windows' share of the bytes read one window at a time and the rate the stage is
    /// priced at in place of its aggregate: for one file set the least bound a probe or its record
    /// has given, kept while a probe finds no class. `None` when the stage is priced at its
    /// aggregate.
    slow: Option<(f64, f64)>,
    /// The rate the stage is priced at every count of [`READER_COUNTS`]: its rate at `workers`
    /// scaled by each count's first-round rate over the one measured at `workers`. Set for a
    /// stage whose placement prices every count.
    #[serde(skip)]
    rounds: Option<[f64; 4]>,
}

impl StageRead {
    /// The rate the stage is priced at.
    fn rate(&self) -> f64 {
        self.slow.map_or(self.aggregate, |(_, bound)| bound)
    }

    fn report(&self, workers: usize) -> serde_json::Value {
        serde_json::json!({"stage_read": {
            "st_dev": self.st_dev, "st_ino": self.st_ino, "workers": workers,
            "windows": self.windows, "read": self.read,
            "aggregate_bytes_per_second": self.aggregate,
            "slow_share": self.slow.map(|(share, _)| share),
            "rate_bytes_per_second": self.rate(),
            "rounds_bytes_per_second": self.rounds}})
    }
}

const STAGE_READ_SCHEMA: u32 = 4;
const STAGE_READ_WINDOW: u64 = 8 << 20;
/// The time a pass may take past its first round before it stops reading.
const STAGE_READ_LIMIT: std::time::Duration = std::time::Duration::from_secs(4);
/// Windows a pass reads of every shard for each leaf drive behind the stage's device, and the
/// least number of windows a pass reads over every shard.
const STAGE_READ_WINDOWS_A_DRIVE: usize = 4;
const STAGE_READ_LEAST: usize = 48;
/// A window read alone is slow-class below this fraction of the fastest window's rate.
const STAGE_SLOW_FRACTION: f64 = 0.5;
/// The slow class holds at least this many windows and this share of the bytes read alone.
const STAGE_SLOW_WINDOWS: usize = 2;
const STAGE_SLOW_SHARE: f64 = 0.1;

/// Position `index` of the van der Corput sequence in base two as a fraction: its numerator and
/// the shift of its denominator (0, 1/2, 1/4, 3/4, 1/8, ...).
fn van_der_corput(index: u64) -> (u64, u32) {
    if index == 0 {
        return (0, 0);
    }
    let bits = index.ilog2() + 1;
    (index.reverse_bits() >> (64 - bits), bits)
}

/// The windows the probe reads of one shard of `len` bytes, in reading order: `count` windows of
/// `window` bytes at the van der Corput positions of the shard's span, each started at a multiple
/// of `align`; a shard no longer than `window` gives one window of its whole length. Every
/// prefix of the order is spread over the shard, so a probe that stops at its limit has read
/// every shard evenly.
fn stage_windows(len: u64, count: usize, window: u64, align: u64) -> Vec<(u64, u64)> {
    if len == 0 {
        return Vec::new();
    }
    if len <= window {
        return vec![(0, len)];
    }
    let span = u128::from(len - window);
    (0..count as u64)
        .map(|index| {
            let (numerator, shift) = van_der_corput(index);
            let at = u64::try_from((span * u128::from(numerator)) >> shift).unwrap_or(u64::MAX);
            let at = at / align * align;
            (at, window.min(len - at))
        })
        .collect()
}

/// The windows beside those of [`stage_windows`] in a shard of `len` bytes: one window after a
/// point while the shard holds it, else one window before, else the point itself.
fn stage_neighbours(points: &[(u64, u64)], len: u64, window: u64) -> Vec<(u64, u64)> {
    points
        .iter()
        .map(|&(at, _)| {
            let at = if at + 2 * window <= len {
                at + window
            } else if at >= window {
                at - window
            } else {
                at
            };
            (at, window.min(len - at))
        })
        .collect()
}

/// The slow class of the windows read one at a time, each as its bytes and its rate: their
/// share of the bytes and their median rate, when at least [`STAGE_SLOW_WINDOWS`] windows read
/// below [`STAGE_SLOW_FRACTION`] of the fastest window's rate and hold at least
/// [`STAGE_SLOW_SHARE`] of the bytes.
fn slow_windows(alone: &[(u64, f64)]) -> Option<(f64, f64)> {
    let fastest = alone
        .iter()
        .fold(0.0f64, |fastest, &(_, rate)| fastest.max(rate));
    let mut slow: Vec<(f64, u64)> = alone
        .iter()
        .copied()
        .filter(|&(_, rate)| rate < STAGE_SLOW_FRACTION * fastest)
        .map(|(bytes, rate)| (rate, bytes))
        .collect();
    let held: u64 = slow.iter().map(|&(_, bytes)| bytes).sum();
    let total: u64 = alone.iter().map(|&(bytes, _)| bytes).sum();
    if slow.len() < STAGE_SLOW_WINDOWS || (held as f64) < STAGE_SLOW_SHARE * total as f64 {
        return None;
    }
    slow.sort_by(|left, right| left.0.total_cmp(&right.0));
    let middle = slow.len() / 2;
    let median = if slow.len() % 2 == 1 {
        slow[middle].0
    } else {
        (slow[middle - 1].0 + slow[middle].0) / 2.0
    };
    Some((held as f64 / total as f64, median))
}

/// The slow class a probe finds behind a record of other shards: its bound is the least of its
/// median rate and the rate that record held; no class stays none.
fn bounded(slow: Option<(f64, f64)>, prior: Option<f64>) -> Option<(f64, f64)> {
    slow.map(|(share, median)| {
        let bound = prior.map_or(median, |prior| median.min(prior));
        (share, bound)
    })
}

/// The slow class a probe finds behind a record of the same shards: a recorded class is kept when
/// the probe finds none, and a found one takes the lesser of its median rate and the recorded
/// bound.
fn kept(slow: Option<(f64, f64)>, recorded: Option<(f64, f64)>) -> Option<(f64, f64)> {
    match (slow, recorded) {
        (Some((share, median)), Some((_, bound))) => Some((share, median.min(bound))),
        (None, recorded) => recorded,
        (slow, None) => slow,
    }
}

/// The shards `manifest` loads from `dir` with their sizes and modification times.
fn stage_files(dir: &Path, manifest: &TensorManifest) -> Result<ShardSet> {
    let shards = manifest
        .entries
        .values()
        .filter(|entry| entry.load)
        .map(|entry| entry.shard.as_str())
        .collect::<std::collections::BTreeSet<_>>();
    ensure!(
        !shards.is_empty(),
        "stage of {} loads no shard",
        dir.display()
    );
    shards
        .into_iter()
        .map(|shard| {
            let path = dir.join(shard);
            let metadata =
                std::fs::metadata(&path).with_context(|| format!("stat {}", path.display()))?;
            let modified = metadata
                .modified()?
                .duration_since(std::time::UNIX_EPOCH)
                .context("shard modification time before the epoch")?;
            Ok((
                shard.to_string(),
                metadata.len(),
                (modified.as_secs() as i64, modified.subsec_nanos() as i32),
            ))
        })
        .collect()
}

/// The windows one probe read: every window of the probe's size read alone as its bytes and
/// rate, the windows planned and read over its passes, the aggregate rate of the windows read
/// together, and that of their first round at every reader count.
#[derive(Debug)]
struct StageProbe {
    alone: Vec<(u64, f64)>,
    windows: usize,
    read: usize,
    aggregate: f64,
    /// Every reader count of [`READER_COUNTS`] with the payload bytes a second of its pass over
    /// the first round; `None` when the probe read `workers` alone.
    rounds: Option<[(usize, f64); 4]>,
}

impl StageProbe {
    /// A pass stopped at its limit.
    #[cfg(test)]
    fn partial(&self) -> bool {
        self.read < self.windows
    }
}

/// Reads `windows` with `count` threads, `count` windows in flight: the first `round` of them
/// whole whatever their time, the rest until `limit` has passed past that round. Returns the
/// windows read and their payload bytes a second.
fn read_together(
    readers: &[SpanReader],
    windows: &[(usize, u64, u64)],
    (count, round, alignment): (usize, usize, usize),
    limit: std::time::Duration,
) -> Result<(usize, f64)> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let began = std::time::Instant::now();
    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::with_capacity(count);
        for _ in 0..count {
            let (readers, windows, next, stop) = (&readers, &windows, &next, &stop);
            handles.push(scope.spawn(move || -> Result<()> {
                let mut buffer = AlignedBytes::new(STAGE_READ_WINDOW as usize, alignment)?;
                while !stop.load(Ordering::Relaxed) {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(shard, at, width)) = windows.get(index) else {
                        break;
                    };
                    readers[shard].read_direct(at, width, buffer.as_mut())?;
                    if began.elapsed() > limit && next.load(Ordering::Relaxed) >= round {
                        stop.store(true, Ordering::Relaxed);
                    }
                }
                Ok(())
            }));
        }
        for handle in handles {
            handle.join().expect("stage read probe reader panicked")?;
        }
        Ok(())
    })?;
    let read = next.load(Ordering::Relaxed).min(windows.len());
    let bytes: u64 = windows[..read].iter().map(|&(_, _, width)| width).sum();
    let elapsed = began.elapsed().as_secs_f64();
    ensure!(
        elapsed.is_finite() && elapsed > 0.0,
        "stage read probe of the windows read together took no time"
    );
    Ok((read, bytes as f64 / elapsed))
}

/// Reads the windows of `files` in `dir` in two passes. The first reads one window at a time,
/// in rounds of one window a shard at the points of [`stage_windows`]; the second reads the
/// windows beside them with `workers` readers, `workers` windows in flight. Each pass reads its
/// first round, one window of every shard, whole whatever its time, and stops at `limit` after
/// it; it keeps what it read, and a first round slower than the limit is the measurement. With
/// `every` the second pass's first round is read before it at every count of [`READER_COUNTS`],
/// ascending.
fn stage_probe(
    dir: &Path,
    files: &[(String, u64, (i64, i32))],
    (workers, count): (usize, usize),
    (every, limit): (bool, std::time::Duration),
) -> Result<StageProbe> {
    ensure!(workers > 0, "stage read probe worker count is zero");
    let mut readers = Vec::with_capacity(files.len());
    let mut alignment = 0u64;
    for (shard, _, _) in files {
        let reader = SpanReader::open(&dir.join(shard), true)?;
        alignment = alignment.max(reader.alignment);
        readers.push(reader);
    }
    let points: Vec<Vec<(u64, u64)>> = files
        .iter()
        .map(|(_, len, _)| stage_windows(*len, count, STAGE_READ_WINDOW, alignment))
        .collect();
    let beside: Vec<Vec<(u64, u64)>> = points
        .iter()
        .zip(files)
        .map(|(windows, (_, len, _))| stage_neighbours(windows, *len, STAGE_READ_WINDOW))
        .collect();
    let rounds = |windows: &[Vec<(u64, u64)>]| -> Vec<(usize, u64, u64)> {
        (0..count)
            .flat_map(|round| {
                windows
                    .iter()
                    .enumerate()
                    .filter_map(move |(shard, windows)| {
                        windows.get(round).map(|&(at, width)| (shard, at, width))
                    })
            })
            .collect()
    };
    let alone = rounds(&points);
    let together = rounds(&beside);
    ensure!(
        !alone.is_empty() && !together.is_empty(),
        "stage of {} holds no window",
        dir.display()
    );
    let mut buffer = AlignedBytes::new(STAGE_READ_WINDOW as usize, alignment as usize)?;
    let mut read_alone = Vec::with_capacity(alone.len());
    let mut alone_read = 0;
    let round = points.iter().filter(|windows| !windows.is_empty()).count();
    let began = std::time::Instant::now();
    for &(shard, at, width) in &alone {
        if alone_read >= round && began.elapsed() > limit {
            break;
        }
        let started = std::time::Instant::now();
        readers[shard].read_direct(at, width, buffer.as_mut())?;
        let took = started.elapsed().as_secs_f64();
        ensure!(
            took.is_finite() && took > 0.0,
            "stage read probe of {} read {} bytes of {} in no time",
            dir.display(),
            width,
            files[shard].0
        );
        // A shard no longer than the window is read whole: its time is the device's latency,
        // so it is no member of a class.
        if width == STAGE_READ_WINDOW {
            read_alone.push((width, width as f64 / took));
        }
        alone_read += 1;
    }
    let pass = |windows: &[(usize, u64, u64)], count: usize| {
        read_together(&readers, windows, (count, round, alignment as usize), limit)
    };
    let mut planned = alone.len();
    let mut read_all = alone_read;
    let rounds = if every {
        ensure!(
            READER_COUNTS.contains(&workers),
            "stage read probe worker count {workers} is no reader count"
        );
        let mut rounds = [(0, 0.0); 4];
        for (slot, count) in rounds.iter_mut().zip(READER_COUNTS) {
            let (read, rate) = pass(&together[..round], count)?;
            *slot = (count, rate);
            planned += round;
            read_all += read;
        }
        Some(rounds)
    } else {
        None
    };
    let (read, aggregate) = pass(&together, workers)?;
    planned += together.len();
    read_all += read;
    Ok(StageProbe {
        alone: read_alone,
        windows: planned,
        read: read_all,
        aggregate,
        rounds,
    })
}

/// The rate at every reader count: `priced`, the rate at `workers`, scaled by each count's
/// first-round rate over the one measured at `workers`.
fn anchored_rates(priced: f64, rounds: [(usize, f64); 4], workers: usize) -> [f64; 4] {
    let first = |count: usize| {
        rounds
            .iter()
            .find(|(other, _)| *other == count)
            .map_or(priced, |&(_, rate)| rate)
    };
    std::array::from_fn(|index| priced * first(READER_COUNTS[index]) / first(workers))
}

/// The read rate of the shards `manifest` loads from `dir`, measured at every setup: its
/// aggregate over the windows its readers read together, or the slow class's bound in its place.
/// `drives`, the leaf drives behind the directory's device, and the shard count set the windows
/// a pass reads of every shard. Under `runtime` the measurement is kept for the directory's
/// device and inode beside its file set: behind a record of the same shards a class once recorded
/// is kept at a bound that only goes down, and behind a record of other shards a class found takes
/// the recorded rate at most. A probe that stopped at its limit is kept as any other. `limit` is
/// the time a pass may take past its first round. With `every` the record carries the stage's
/// rate at every reader count of [`READER_COUNTS`]: its rate at `workers`, the aggregate or the
/// slow class's bound, scaled by each count's first-round rate over the one measured at `workers`.
fn stage_read(
    dir: &Path,
    manifest: &TensorManifest,
    runtime: &Path,
    (workers, drives): (usize, usize),
    limit: std::time::Duration,
    every: bool,
) -> Result<StageRead> {
    use std::os::unix::fs::MetadataExt;
    let metadata = std::fs::metadata(dir).with_context(|| format!("stat {}", dir.display()))?;
    let (st_dev, st_ino) = (metadata.dev(), metadata.ino());
    std::fs::create_dir_all(runtime)
        .with_context(|| format!("create runtime directory {}", runtime.display()))?;
    let path = runtime.join(format!(
        "disk-read-stage-v{STAGE_READ_SCHEMA}-{st_dev}-{st_ino}.json"
    ));
    let prior = std::fs::read(&path)
        .ok()
        .map(|bytes| -> Result<StageRead> {
            let cache: StageRead = serde_json::from_slice(&bytes)
                .with_context(|| format!("read stage read calibration {}", path.display()))?;
            ensure!(
                cache.schema == STAGE_READ_SCHEMA
                    && cache.st_dev == st_dev
                    && cache.st_ino == st_ino,
                "stage read calibration directory mismatch {}",
                path.display()
            );
            Ok(cache)
        })
        .transpose()?;
    let files = stage_files(dir, manifest)?;
    let count = STAGE_READ_WINDOWS_A_DRIVE
        .checked_mul(drives)
        .context("stage read window count overflow")?
        .max(STAGE_READ_LEAST.div_ceil(files.len()));
    let probe = stage_probe(dir, &files, (workers, count), (every, limit))?;
    let class = slow_windows(&probe.alone);
    let slow = match &prior {
        Some(prior) if prior.files == files => kept(class, prior.slow),
        Some(prior) => bounded(class, Some(prior.rate())),
        None => class,
    };
    let mut measured = StageRead {
        schema: STAGE_READ_SCHEMA,
        st_dev,
        st_ino,
        files,
        windows: probe.windows,
        read: probe.read,
        aggregate: probe.aggregate,
        slow,
        rounds: None,
    };
    measured.rounds = probe.rounds.map(|rounds| {
        let anchored = anchored_rates(measured.rate(), rounds, workers);
        std::array::from_fn(|index| {
            if READER_COUNTS[index] == workers {
                measured.rate()
            } else {
                anchored[index]
            }
        })
    });
    super::super::closure::write_cache(&path, &measured)?;
    if crate::backend::diagnostics_enabled() {
        eprintln!("{}", measured.report(workers));
    }
    Ok(measured)
}

/// Writes a stage's record into `runtime` as a probe of a slow drive keeps it: the stage's file
/// set and a class of `share` of the bytes at `bound` bytes a second.
#[cfg(test)]
fn plant_stage_bound(
    runtime: &Path,
    dir: &Path,
    manifest: &TensorManifest,
    (share, bound): (f64, f64),
) -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    let metadata = std::fs::metadata(dir)?;
    let record = StageRead {
        schema: STAGE_READ_SCHEMA,
        st_dev: metadata.dev(),
        st_ino: metadata.ino(),
        files: stage_files(dir, manifest)?,
        windows: 0,
        read: 0,
        aggregate: bound,
        slow: Some((share, bound)),
        rounds: None,
    };
    super::super::closure::write_cache(
        &runtime.join(format!(
            "disk-read-stage-v{STAGE_READ_SCHEMA}-{}-{}.json",
            record.st_dev, record.st_ino
        )),
        &record,
    )
}

/// Writes the calibration of `dir`'s shard directory into `runtime` with `rates` at the reader
/// counts of [`READER_COUNTS`], as an earlier setup kept it. Returns the count the rule picks.
#[cfg(test)]
fn plant_reader_calibration(runtime: &Path, dir: &Path, rates: [f64; 4]) -> Result<usize> {
    use std::os::unix::fs::MetadataExt;
    let metadata = std::fs::metadata(dir)?;
    let (st_dev, st_ino) = (metadata.dev(), metadata.ino());
    let workers = pick_disk_workers(&rates)?;
    std::fs::write(
        runtime.join(format!(
            "disk-read-workers-v{DISK_READ_SCHEMA}-{st_dev}-{st_ino}.json"
        )),
        serde_json::to_vec(&DiskReadWorkers {
            schema: DISK_READ_SCHEMA,
            st_dev,
            st_ino,
            probe_bytes: 83886080,
            rates,
            workers,
        })?,
    )?;
    Ok(workers)
}

/// manifest's dense linears.
/// Device and source bytes of every block, plus its staging and transfer workspace.
struct DenseSizing {
    layers: Vec<usize>,
    source_layers: Vec<usize>,
    fill_largest: Vec<usize>,
    fill_workers: usize,
    largest: usize,
    staging: usize,
    transient: usize,
}

/// Sizing of a manifest's dense linears: a dequantized entry's device slot holds its BF16 tile, a pass-through
/// entry's holds its stored bytes, and a stored type with no device path is an error.
fn dense_sizing(manifest: &TensorManifest, layers: usize) -> Result<DenseSizing> {
    let mut device_layers = vec![0usize; layers];
    let mut source_layers = vec![0usize; layers];
    let mut fill_largest = vec![0usize; layers];
    let mut dequant_layer = vec![false; layers];
    let mut shards = std::collections::BTreeSet::new();
    let mut tensors = 0usize;
    let mut largest = 0usize;
    for (name, entry) in &manifest.entries {
        if let Some(layer) = entry.layer
            && entry.load
            && entry.shape.len() == 2
        {
            let device_bytes = device_slot_bytes(name, entry)?;
            let index = layer as usize;
            device_layers[index] += device_bytes;
            source_layers[index] += entry.bytes;
            fill_largest[index] = fill_largest[index].max(entry.bytes);
            shards.insert(entry.shard.as_str());
            tensors += 1;
            largest = largest.max(device_bytes);
            if dequantizes(entry.quant) {
                dequant_layer[index] = true;
            }
        }
    }
    let fill_workers = if tensors > 0 {
        fill_in_flight(shards.len(), tensors)
    } else {
        0
    };
    let staging = dequant_layer
        .iter()
        .zip(&source_layers)
        .filter_map(|(dequant, source)| dequant.then_some(*source))
        .max()
        .unwrap_or(0);
    let transient = manifest
        .entries
        .iter()
        .filter(|(_, entry)| entry.load && dequantizes(entry.quant))
        .map(|(_, entry)| entry.bytes)
        .max()
        .unwrap_or(0);
    Ok(DenseSizing {
        layers: device_layers,
        source_layers,
        fill_largest,
        fill_workers,
        largest,
        staging,
        transient,
    })
}

/// Bytes the dense placer read at setup: device free and total, the owned reserve, the largest matrix, and the host
/// budget after `slot_count * slot + largest + 4 GiB`.
#[derive(Clone, Copy)]
struct PlacementFacts {
    free_bytes: usize,
    total_bytes: usize,
    owned_bytes: usize,
    largest_bytes: usize,
    host_available_bytes: Option<usize>,
    device_budget: usize,
    host_budget: usize,
}

struct PlacedLayers {
    tier: Option<DenseTier>,
    #[cfg(test)]
    facts: PlacementFacts,
}

/// Device budget and host budget for `layers`, then the `DensePlacement` those budgets produce. `host_available` is
/// measured only when the layers do not all fit the device budget. Visit count 1 spends no host budget.
/// `supply_workers` is the calibrated disk supply worker count; the reserve is charged for the
/// workers the placement spawns, at most one per streamed layer.
fn plan_dense_layers(
    (layers, source_layers, largest, owned, media): (&[usize], &[usize], usize, usize, usize),
    placement: Placement,
    (free, total, host_available): (usize, usize, Option<usize>),
    slot_count: usize,
    supply_workers: usize,
    visits: usize,
) -> Result<(crate::prefill::DensePlacement, PlacementFacts)> {
    use crate::prefill::DensePlacement;
    DensePlacement::host_budget_for_visits(0, visits)?;
    let mut device_budget = DensePlacement::device_budget(free, total, owned, 0, media)?;
    if placement != Placement::Derived {
        let slots = 2 * layers.iter().copied().max().context("no streamed layers")?;
        ensure!(
            slots <= device_budget,
            "two block slots exceed the device budget"
        );
        device_budget = slots;
    }
    let probe = DensePlacement::with_allocations(
        layers,
        layers,
        Some(source_layers),
        device_budget,
        0,
        0,
        slot_count,
    )?;
    let (host_budget, host_available) = if probe.slot_bytes > 0 {
        let available = host_available.context("host tier without a measured host budget")?;
        let spawned = supply_workers.min(probe.slots.iter().flatten().count());
        let reserved = pinned_host_reserve(spawned, probe.slot_bytes, largest)?;
        ensure!(
            available >= reserved,
            "dense pinned staging and host reserve exceed available RAM: need={reserved} available={available}"
        );
        let host_bytes = match placement {
            Placement::Derived => {
                DensePlacement::host_budget_for_visits(available - reserved, visits)?
            }
            #[cfg(test)]
            Placement::Streamed => available - reserved,
            #[cfg(test)]
            Placement::StreamedDisk => 0,
        };
        (host_bytes, Some(available))
    } else {
        (0, None)
    };
    let plan = DensePlacement::with_allocations(
        layers,
        layers,
        Some(source_layers),
        device_budget,
        host_budget,
        0,
        slot_count,
    )?;
    ensure!(
        placement == Placement::Derived || plan.resident_bytes == 0,
        "{placement:?} placement kept a resident block"
    );
    Ok((
        plan,
        PlacementFacts {
            free_bytes: free,
            total_bytes: total,
            owned_bytes: owned,
            largest_bytes: largest,
            host_available_bytes: host_available,
            device_budget,
            host_budget,
        },
    ))
}

/// Dense streaming of `layers` (per-layer device matrix bytes, `largest` device matrix) beside `owned` resident bytes:
/// placement derived from free device memory and host RAM, or forced streamed / disk-only. `source_layers` sizes the
/// host/disk tier; it equals `layers` for a native BF16 manifest and is the stored source size for a quantized one.
/// Host-tier copies are filled from `base` in `roles` order before the first `begin`.
fn place_layers(
    component: &'static str,
    d: &Device,
    base: &mut Source<'_>,
    (layers, source_layers, largest, owned, media): (&[usize], &[usize], usize, usize, usize),
    (placement, visits): (Placement, usize),
    name: impl Fn(usize) -> String,
    roles: &[&str],
) -> Result<PlacedLayers> {
    use crate::prefill::DensePlacement;
    let (free, total) = d.ctx.mem_get_info()?;
    let mut device_budget = DensePlacement::device_budget(free, total, owned, 0, media)?;
    if placement != Placement::Derived {
        let slots = 2 * layers.iter().copied().max().context("no streamed layers")?;
        ensure!(
            slots <= device_budget,
            "two block slots exceed the device budget"
        );
        device_budget = slots;
    }
    let extent = layers
        .iter()
        .try_fold(0usize, |sum, &bytes| sum.checked_add(bytes))
        .context("dense weight extent overflow")?;
    let (host_available, supply_workers) = if extent > device_budget {
        (
            Some(usize::try_from(
                crate::backend::cuda::calibrate::host_memory(Path::new("/"))?,
            )?),
            dense_supply_workers(&base.reader.dir, base.manifest)?,
        )
    } else {
        (None, 0)
    };
    let (plan, facts) = plan_dense_layers(
        (layers, source_layers, largest, owned, media),
        placement,
        (free, total, host_available),
        2,
        supply_workers,
        visits,
    )?;
    let used_slots = plan
        .slots
        .iter()
        .flatten()
        .copied()
        .max()
        .map(|index| index + 1)
        .unwrap_or(0);
    if crate::backend::diagnostics_enabled() {
        eprintln!(
            "{}",
            serde_json::json!({"h3_dense_placement": &plan, "mode": format!("{placement:?}"), "streaming_slots": used_slots, "free_bytes": facts.free_bytes, "total_bytes": facts.total_bytes, "owned_block_bytes": facts.owned_bytes, "largest_bytes": facts.largest_bytes, "device_budget": facts.device_budget, "host_budget": facts.host_budget, "host_available_bytes": facts.host_available_bytes})
        );
    }
    let tier = bind_layers(
        StageLayers {
            component,
            source_layers,
            roles,
            visits: Some(visits),
            workers: supply_workers,
        },
        d,
        base,
        plan,
        name,
    )?;
    #[cfg(test)]
    {
        Ok(PlacedLayers { tier, facts })
    }
    #[cfg(not(test))]
    {
        Ok(PlacedLayers { tier })
    }
}

/// The layers of one stage as `bind_layers` binds them.
struct StageLayers<'a> {
    component: &'static str,
    source_layers: &'a [usize],
    roles: &'a [&'a str],
    /// The count of visits the stage makes of its layers, when the stage declares it.
    visits: Option<usize>,
    /// Readers the stage's disk supply spawns: the calibrated count, or the count its placement
    /// was priced at.
    workers: usize,
}

fn bind_layers(
    stage: StageLayers<'_>,
    d: &Device,
    base: &mut Source<'_>,
    plan: crate::prefill::DensePlacement,
    name: impl Fn(usize) -> String,
) -> Result<Option<DenseTier>> {
    let StageLayers {
        component,
        source_layers,
        roles,
        visits,
        workers,
    } = stage;
    let tier = if plan.slot_bytes > 0 {
        let dir = base.reader.dir.clone();
        let host_tier = plan.host.clone();
        let fp16 = d.info.arch.fp16_stored_half();
        let mut dense = crate::backend::cuda::weights::DenseStreaming::new(
            &dir,
            base.manifest,
            plan,
            d,
            None,
            visits,
            workers,
        )?;
        let mut requests = Vec::new();
        let mut checks = Vec::new();
        let mut largest = 0usize;
        for layer in (0..source_layers.len()).filter(|&layer| host_tier[layer]) {
            let name = name(layer);
            let (layout, _) = matrix_layout(base.manifest, &name, roles)?;
            let host = dense
                .host_layer(layer)?
                .with_context(|| format!("{name}: host tier without a pinned copy"))?;
            ensure!(
                host.len() >= source_layers[layer],
                "{name}: pinned copy size"
            );
            let mut source_offset = 0usize;
            for (role, (offset, _)) in &layout {
                let tensor = format!("{name}.{role}");
                let entry = &base.manifest.entries[&tensor];

                let at = if entry.quant.is_some() {
                    source_offset
                } else {
                    2 * offset
                };
                let cast = weight_fill_cast(fp16, entry);
                requests.push(OwnedRead {
                    name: tensor.clone(),
                    entry: entry.clone(),
                    dest: unsafe { host.as_mut_ptr().add(at) },
                    dest_len: entry.bytes,
                    cast,
                });
                checks.push(FillCheck {
                    layer,
                    tensor,
                    dtype: fill_element_dtype(cast, entry.dtype),
                    quant: entry.quant,
                    at,
                    bytes: entry.bytes,
                });
                largest = largest.max(entry.bytes);
                source_offset += entry.bytes;
            }
        }
        let slot_count = used_dense_slots(&dense.plan);
        let slot_bytes = dense.plan.slot_bytes;
        Some(DenseTier::schedule(
            component,
            dense,
            &dir,
            requests,
            checks,
            (slot_count, slot_bytes, largest),
        )?)
    } else {
        None
    };
    Ok(tier)
}

type StoredOffsets = Vec<Vec<(String, usize)>>;

struct VectorArenaLayout {
    offsets: BTreeMap<String, (usize, usize, Dtype)>,
    bytes: usize,
}

impl VectorArenaLayout {
    fn new(manifest: &TensorManifest, spec: &H3Spec) -> Result<Self> {
        let dropped = spec
            .dropped_blocks
            .as_deref()
            .context("HyperFlow dropped blocks")?;
        let mut offsets = BTreeMap::new();
        let mut bytes = 0usize;
        let mut add = |name: String, len: usize, dtype: Dtype| -> Result<()> {
            ensure!(len > 0, "{name}: empty vector arena tensor");
            let offset = bytes;
            bytes = bytes
                .checked_add(stored_allocation_bytes(len, 256)?)
                .context("vector arena extent overflow")?;
            ensure!(
                offsets.insert(name.clone(), (offset, len, dtype)).is_none(),
                "duplicate vector arena tensor {name}"
            );
            Ok(())
        };
        for layer in 0..spec.layers {
            for (role, width) in [
                ("norm1", spec.hidden),
                ("norm2", spec.hidden),
                ("attn.norm_q", spec.head_dim),
                ("attn.norm_k", spec.head_dim),
            ] {
                add(
                    format!("transformer_blocks.{layer}.{role}.weight"),
                    width.checked_mul(2).context("norm extent overflow")?,
                    Dtype::BF16,
                )?;
            }
            if dropped.contains(&layer) {
                add(
                    format!("transformer_blocks.{layer}.identity"),
                    2,
                    Dtype::BF16,
                )?;
            }
        }
        for (name, entry) in &manifest.entries {
            if entry.load && entry.layer.is_some() && name.ends_with(".wscale") {
                ensure!(
                    entry.dtype == Dtype::F32 && entry.shape.len() == 1,
                    "{name}: vector arena scale layout"
                );
                add(name.clone(), entry.bytes, Dtype::F32)?;
            }
        }
        Ok(Self { offsets, bytes })
    }
}

fn stored_allocation_granularity(d: &Device) -> Result<usize> {
    #[cfg(feature = "cuda")]
    let granularity = {
        use cudarc::driver::sys::{self, CUmemAllocationGranularity_flags as G};
        #[repr(C)]
        struct DeviceLocation {
            type_: sys::CUmemLocationType,
            id: std::ffi::c_int,
        }
        const _: () = assert!(
            std::mem::size_of::<DeviceLocation>() == std::mem::size_of::<sys::CUmemLocation>()
        );
        const _: () = assert!(
            std::mem::align_of::<DeviceLocation>() == std::mem::align_of::<sys::CUmemLocation>()
        );
        let mut properties: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
        properties.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        properties.location = unsafe {
            std::mem::transmute::<DeviceLocation, sys::CUmemLocation>(DeviceLocation {
                type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
                id: d.ctx.cu_device(),
            })
        };
        let mut granularity = 0;
        unsafe {
            sys::cuMemGetAllocationGranularity(
                &mut granularity,
                &properties,
                G::CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
            )
            .result()?;
        }
        granularity
    };
    #[cfg(feature = "rocm")]
    let granularity = d.ctx.allocation_granularity()?;
    ensure!(granularity > 0, "zero stored allocation granularity");
    Ok(granularity)
}

fn stored_allocation_bytes(bytes: usize, granularity: usize) -> Result<usize> {
    ensure!(granularity > 0, "zero stored allocation granularity");
    bytes
        .div_ceil(granularity)
        .checked_mul(granularity)
        .context("stored allocation extent overflow")
}

fn stored_allocation_costs(
    manifest: &TensorManifest,
    spec: &H3Spec,
    granularity: usize,
    owned: usize,
) -> Result<(Vec<usize>, usize)> {
    let mut layers = vec![0usize; spec.layers];
    let arena = VectorArenaLayout::new(manifest, spec)?;
    let logical_metadata = arena
        .offsets
        .iter()
        .filter(|(name, _)| !name.ends_with(".identity"))
        .try_fold(0usize, |sum, (_, (_, bytes, _))| {
            sum.checked_add(*bytes).context("stored metadata extent")
        })?;
    for (name, entry) in &manifest.entries {
        let Some(layer) = entry.layer else { continue };
        if !entry.load {
            continue;
        }
        let layer = layer as usize;
        ensure!(layer < spec.layers, "{name}: stored allocation layer");
        if entry.shape.len() == 2 {
            layers[layer] = layers[layer]
                .checked_add(stored_allocation_bytes(entry.bytes, granularity)?)
                .context("stored layer allocation extent")?;
        }
    }
    let arena_bytes = stored_allocation_bytes(arena.bytes, granularity)?;
    let owned = owned
        .checked_sub(logical_metadata)
        .and_then(|n| n.checked_add(arena_bytes))
        .context("stored owned allocation extent")?;
    Ok((layers, owned))
}

#[cfg(test)]
fn trace_placement_pool(d: &Device, phase: &str) -> Result<()> {
    #[cfg(feature = "cuda")]
    let (reserved, used, event_tracking) = {
        use cudarc::driver::sys::{self, CUmemPool_attribute};
        let mut pool = std::ptr::null_mut();
        let (mut reserved, mut used) = (0u64, 0u64);
        unsafe {
            sys::cuDeviceGetDefaultMemPool(&mut pool, d.ctx.cu_device()).result()?;
            sys::cuMemPoolGetAttribute(
                pool,
                CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
                (&mut reserved as *mut u64).cast(),
            )
            .result()?;
            sys::cuMemPoolGetAttribute(
                pool,
                CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
                (&mut used as *mut u64).cast(),
            )
            .result()?;
        }
        (reserved, used, d.ctx.is_event_tracking())
    };
    #[cfg(feature = "rocm")]
    let (reserved, used, event_tracking) = {
        let (reserved, used) = d.ctx.default_mem_pool_usage()?;
        (reserved, used, false)
    };
    eprintln!(
        "{}",
        serde_json::json!({"h3_placement_pool": {
            "phase": phase, "reserved_bytes": reserved, "used_bytes": used,
            "free_bytes": d.ctx.mem_get_info()?.0,
            "event_tracking": event_tracking, "synchronized": false
        }})
    );
    Ok(())
}

/// Charged device bytes of one layer. A `.down.weight` charges `stored_low_rank_pitch(rank) * K * 2`, then the allocation granule.
fn stored_layer_charge(
    manifest: &TensorManifest,
    layer: usize,
    granularity: usize,
) -> Result<usize> {
    let layer_id = u32::try_from(layer).context("stored layer id")?;
    let mut sum = 0usize;
    for (name, entry) in &manifest.entries {
        if entry.layer != Some(layer_id) || !entry.load || entry.shape.len() != 2 {
            continue;
        }
        let bytes = if name.ends_with(".down.weight") {
            ensure!(
                entry.dtype == Dtype::BF16 && entry.shape.len() == 2,
                "{name} low-rank down layout"
            );
            let (rank, k) = (entry.shape[0], entry.shape[1]);
            let stored = rank
                .checked_mul(k)
                .and_then(|n| n.checked_mul(2))
                .with_context(|| format!("{name} low-rank down bytes"))?;
            ensure!(
                entry.bytes == stored && rank > 0,
                "{name} low-rank down bytes"
            );
            low_rank_overread(name, rank, k)?.1
        } else {
            entry.bytes
        };
        sum = sum
            .checked_add(stored_allocation_bytes(bytes, granularity)?)
            .with_context(|| format!("{name} stored layer charge"))?;
    }
    Ok(sum)
}

/// `(over-read of the last short down, largest past-end over-read)` in packed order, in bytes.
fn low_rank_layer_tail(
    packed: &[(String, usize)],
    manifest: &TensorManifest,
    packed_bytes: usize,
) -> Result<(usize, usize)> {
    let mut last_short = 0usize;
    let mut max_past_end = 0usize;
    for item in packed {
        let name = &item.0;
        let offset = item.1;
        if !name.ends_with(".down.weight") {
            continue;
        }
        let entry = manifest
            .entries
            .get(name)
            .with_context(|| format!("manifest lacks {name}"))?;
        ensure!(
            entry.dtype == Dtype::BF16 && entry.shape.len() == 2,
            "{name} low-rank down layout"
        );
        let (rank, k) = (entry.shape[0], entry.shape[1]);
        let stored = rank
            .checked_mul(k)
            .and_then(|n| n.checked_mul(2))
            .with_context(|| format!("{name} low-rank down bytes"))?;
        ensure!(
            entry.bytes == stored && rank > 0,
            "{name} low-rank down bytes"
        );
        let (pitch, pitched) = low_rank_overread(name, rank, k)?;
        if pitch == rank {
            continue;
        }
        let overread = pitched
            .checked_sub(stored)
            .with_context(|| format!("{name} low-rank over-read"))?;
        last_short = overread;
        let after = packed_bytes
            .checked_sub(offset)
            .and_then(|n| n.checked_sub(stored))
            .with_context(|| format!("{name} low-rank tail"))?;
        max_past_end = max_past_end.max(overread.saturating_sub(after));
    }
    Ok((last_short, max_past_end))
}

/// `(plan, device budget, host budget, available host bytes)` for one charged table.
/// `supply_workers` is the calibrated disk supply worker count; the reserve is charged for the
/// workers the placement spawns, at most one per streamed layer.
fn stored_compact(
    (placement, visits): (Placement, usize),
    charged_device: &[usize],
    charged_slots: &[usize],
    kept_source: &[usize],
    device_cap: usize,
    (largest, supply_workers): (usize, usize),
    granularity: usize,
) -> Result<(crate::prefill::DensePlacement, usize, usize, Option<usize>)> {
    use crate::prefill::DensePlacement;
    ensure!(
        charged_device.len() == charged_slots.len() && charged_device.len() == kept_source.len(),
        "stored placement extent"
    );
    DensePlacement::host_budget_for_visits(0, visits)?;
    let mut device_budget = device_cap;
    if placement != Placement::Derived {
        let slots = 2 * charged_slots
            .iter()
            .copied()
            .max()
            .context("no stored transformer block")?;
        ensure!(
            slots <= device_budget,
            "two block slots exceed the device budget"
        );
        device_budget = slots
            .checked_add(
                charged_device
                    .len()
                    .checked_mul(granularity)
                    .context("stored streaming setup extent")?,
            )
            .context("stored streaming setup extent")?;
        ensure!(
            device_budget <= device_cap,
            "stored streaming setup exceeds the device budget"
        );
    }
    let probe = DensePlacement::with_allocations(
        charged_device,
        charged_slots,
        Some(kept_source),
        device_budget,
        0,
        granularity,
        2,
    )?;
    let host_available = if probe.slot_bytes > 0 {
        Some(usize::try_from(
            crate::backend::cuda::calibrate::host_memory(Path::new("/"))?,
        )?)
    } else {
        None
    };
    let host_budget = if let Some(available) = host_available {
        let spawned = supply_workers.min(probe.slots.iter().flatten().count());
        let budget = available
            .checked_sub(pinned_host_reserve(spawned, probe.slot_bytes, largest)?)
            .context("stored pinned staging and host reserve exceed available RAM")?;
        match placement {
            Placement::Derived => DensePlacement::host_budget_for_visits(budget, visits)?,
            #[cfg(test)]
            Placement::Streamed => budget,
            #[cfg(test)]
            Placement::StreamedDisk => 0,
        }
    } else {
        0
    };
    let compact = DensePlacement::with_allocations(
        charged_device,
        charged_slots,
        Some(kept_source),
        device_budget,
        host_budget,
        granularity,
        2,
    )?;
    Ok((compact, device_budget, host_budget, host_available))
}

/// `(resident, host tier, streamed)` among the kept layers.
fn placement_counts(compact: &crate::prefill::DensePlacement) -> (usize, usize, usize) {
    let slots = compact.slots.iter().filter(|slot| slot.is_some()).count();
    let host = compact.host.iter().filter(|flag| **flag).count();
    (compact.slots.len() - slots, host, slots)
}

/// HyperFlow transformer blocks. Dropped layers stay out of `DensePlacement` and come back as empty slots.
/// `packed` contains stored byte offsets; placement prices allocations at the reported granularity.
fn place_stored_layers(
    d: &Device,
    base: &mut Source<'_>,
    spec: &H3Spec,
    sizing: &DenseSizing,
    owned: usize,
    (placement, visits, selected): (Placement, usize, Option<crate::prefill::DensePlacement>),
) -> Result<(Option<DenseTier>, StoredOffsets)> {
    use crate::prefill::DensePlacement;
    let dropped = spec
        .dropped_blocks
        .as_deref()
        .context("HyperFlow dropped blocks")?;
    let mut order = vec![Vec::new(); spec.layers];
    let mut packed = vec![Vec::new(); spec.layers];
    let mut cursor = vec![0usize; spec.layers];
    for (name, entry) in &base.manifest.entries {
        let Some(layer) = entry.layer else {
            continue;
        };
        if !entry.load || entry.shape.len() != 2 {
            continue;
        }
        let layer = layer as usize;
        ensure!(
            layer < spec.layers,
            "stored linear {name} is outside {} layers",
            spec.layers
        );
        let bytes = device_slot_bytes(name, entry)?;
        ensure!(bytes == entry.bytes, "{name} is not pass-through");
        ensure!(cursor[layer].is_multiple_of(16), "stored factor alignment");
        match entry.dtype {
            Dtype::BF16 | Dtype::I8 => {}
            other => bail!("{name}: stored dtype {other:?}"),
        }
        packed[layer].push((name.clone(), cursor[layer]));
        order[layer].push(name.clone());
        cursor[layer] = cursor[layer]
            .checked_add(entry.bytes)
            .with_context(|| format!("{name} stored offset"))?;
    }
    for (layer, &bytes) in cursor.iter().enumerate() {
        ensure!(
            bytes == sizing.layers[layer] && bytes == sizing.source_layers[layer],
            "block {layer} stored bytes"
        );
    }
    let mut kept_device = Vec::new();
    let mut kept_source = Vec::new();
    let mut kept_index = Vec::new();
    for layer in 0..spec.layers {
        let (device, source) = (sizing.layers[layer], sizing.source_layers[layer]);
        if dropped.contains(&layer) {
            ensure!(
                device == 0 && source == 0,
                "dropped block {layer} stores a linear"
            );
            continue;
        }
        ensure!(device > 0, "block {layer} has no stored linear");
        ensure!(
            device == source,
            "block {layer} device bytes differ from the stored bytes"
        );
        kept_device.push(device);
        kept_source.push(source);
        kept_index.push(layer);
    }
    ensure!(!kept_device.is_empty(), "no stored transformer block");
    let granularity = stored_allocation_granularity(d)?;
    let mut last_short_overread = 0usize;
    let mut max_past_end = 0usize;
    let mut layer_tails = vec![0usize; spec.layers];
    for &layer in &kept_index {
        let (last, past) = low_rank_layer_tail(&packed[layer], base.manifest, cursor[layer])?;
        last_short_overread = last_short_overread.max(last);
        max_past_end = max_past_end.max(past);
        layer_tails[layer] = last.max(past);
    }
    let layer_tail_bytes = layer_tails.iter().copied().max().unwrap_or(0);
    let charged_device_after = kept_index
        .iter()
        .map(|&layer| stored_layer_charge(base.manifest, layer, granularity))
        .collect::<Result<Vec<_>>>()?;
    let charged_slots_after = kept_index
        .iter()
        .map(|&layer| {
            let bytes = cursor[layer]
                .checked_add(layer_tails[layer])
                .context("stored layer tail")?;
            stored_allocation_bytes(bytes, granularity)
        })
        .collect::<Result<Vec<_>>>()?;
    #[cfg(test)]
    trace_placement_pool(d, "before_placement")?;
    let (compact, cold) = if let Some(selected) = selected {
        ensure!(
            selected.slots.len() == kept_index.len()
                && selected
                    .slots
                    .iter()
                    .zip(&charged_slots_after)
                    .all(|(slot, &bytes)| slot.is_none() || bytes <= selected.slot_bytes),
            "resident HyperFlow plan cannot hold padded stored slots"
        );
        (selected, None)
    } else {
        let (charged_layers, owned) =
            stored_allocation_costs(base.manifest, spec, granularity, owned)?;
        let charged_device: Vec<_> = kept_index
            .iter()
            .map(|&layer| charged_layers[layer])
            .collect();
        let charged_slots: Vec<_> = kept_device
            .iter()
            .map(|&bytes| stored_allocation_bytes(bytes, granularity))
            .collect::<Result<_>>()?;
        let (free, total) = d.ctx.mem_get_info()?;
        let device_cap = DensePlacement::device_budget(free, total, owned, 0, 0)?;
        let supply_workers = dense_supply_workers(&base.reader.dir, base.manifest)?;
        let (before, ..) = stored_compact(
            (placement, visits),
            &charged_device,
            &charged_slots,
            &kept_source,
            device_cap,
            (sizing.largest, supply_workers),
            granularity,
        )?;
        let (compact, device_budget, host_budget, host_available) = stored_compact(
            (placement, visits),
            &charged_device_after,
            &charged_slots_after,
            &kept_source,
            device_cap,
            (sizing.largest, supply_workers),
            granularity,
        )?;
        let facts = PlacementFacts {
            free_bytes: free,
            total_bytes: total,
            owned_bytes: owned,
            largest_bytes: sizing.largest,
            host_available_bytes: host_available,
            device_budget,
            host_budget,
        };
        (compact, Some((before, facts)))
    };
    ensure!(
        compact.slots.len() == kept_index.len() && compact.host.len() == kept_index.len(),
        "stored placement extent"
    );
    let mut slots = vec![None; spec.layers];
    let mut host_flags = vec![false; spec.layers];
    for (index, &layer) in kept_index.iter().enumerate() {
        slots[layer] = compact.slots[index];
        host_flags[layer] = compact.host[index];
    }
    let mut slot_bytes = 0usize;
    for (&layer, slot) in kept_index.iter().zip(&compact.slots) {
        if slot.is_some() {
            let bytes = cursor[layer]
                .checked_add(layer_tails[layer])
                .context("stored slot tail")?;
            slot_bytes = slot_bytes.max(bytes);
        }
    }
    let resident_bytes = kept_device
        .iter()
        .zip(&compact.slots)
        .filter_map(|(&bytes, slot)| slot.is_none().then_some(bytes))
        .sum();
    let plan = DensePlacement {
        slots,
        host: host_flags,
        slot_bytes,
        resident_bytes,
        host_bytes: compact.host_bytes,
        disk_bytes: compact.disk_bytes,
    };
    if let Some((before, facts)) = cold {
        let mut before_slot_bytes = 0usize;
        for (&layer, slot) in kept_index.iter().zip(&before.slots) {
            if slot.is_some() {
                before_slot_bytes = before_slot_bytes.max(cursor[layer]);
            }
        }
        let used_slots = compact
            .slots
            .iter()
            .flatten()
            .copied()
            .max()
            .map(|index| index + 1)
            .unwrap_or(0);
        let charged_slot_bytes = used_slots
            .checked_mul(compact.slot_bytes)
            .context("stored slot bytes")?;
        let predicted_free = facts
            .free_bytes
            .checked_sub(facts.owned_bytes)
            .and_then(|bytes| bytes.checked_sub(compact.resident_bytes))
            .and_then(|bytes| bytes.checked_sub(charged_slot_bytes))
            .and_then(|bytes| {
                bytes.checked_sub(
                    compact.slots.iter().filter(|slot| slot.is_some()).count() * granularity,
                )
            })
            .context("stored placement physical extent exceeds free VRAM")?;
        let (before_resident, before_host, before_slots) = placement_counts(&before);
        let (after_resident, after_host, after_slots) = placement_counts(&compact);
        eprintln!(
            "{}",
            serde_json::json!({"h3_dense_placement": &plan, "mode": format!("{placement:?}"), "streaming_slots": used_slots, "free_bytes": facts.free_bytes, "total_bytes": facts.total_bytes, "owned_block_bytes": facts.owned_bytes, "largest_bytes": facts.largest_bytes, "device_budget": facts.device_budget, "host_budget": facts.host_budget, "host_available_bytes": facts.host_available_bytes, "allocation_granularity": granularity, "charged_resident_bytes": compact.resident_bytes, "charged_slot_bytes": compact.slot_bytes, "predicted_min_driver_free_after_placement": predicted_free})
        );
        eprintln!(
            "{}",
            serde_json::json!({"h3_dense_placement_tail": {"before_resident": before_resident, "before_host": before_host, "before_slots": before_slots, "before_slot_bytes": before_slot_bytes, "after_resident": after_resident, "after_host": after_host, "after_slots": after_slots, "after_slot_bytes": slot_bytes, "last_short_overread_bytes": last_short_overread, "max_past_end_bytes": max_past_end, "layer_tail_bytes": layer_tail_bytes}})
        );
    }
    let mut tier = None;
    if plan.slot_bytes > 0 {
        let dir = base.reader.dir.clone();
        let fp16 = d.info.arch.fp16_stored_half();
        let mut dense = crate::backend::cuda::weights::DenseStreaming::new(
            &dir,
            base.manifest,
            plan,
            d,
            Some(&order),
            Some(visits),
            dense_supply_workers(&base.reader.dir, base.manifest)?,
        )?;
        let mut requests = Vec::new();
        let mut checks = Vec::new();
        let mut largest = 0usize;
        for (layer, names) in order.iter().enumerate() {
            if !dense.plan.host[layer] {
                continue;
            }
            let host = dense.host_layer(layer)?.with_context(|| {
                format!("transformer_blocks.{layer}: host tier without a pinned copy")
            })?;
            ensure!(
                host.len() == sizing.source_layers[layer],
                "transformer_blocks.{layer}: pinned copy size"
            );
            let mut offset = 0usize;
            for name in names {
                let entry = base
                    .manifest
                    .entries
                    .get(name)
                    .with_context(|| format!("manifest lacks {name}"))?
                    .clone();
                ensure!(offset.is_multiple_of(16), "stored factor alignment");
                ensure!(
                    matches!(entry.dtype, Dtype::BF16 | Dtype::I8),
                    "{name}: stored dtype {:?}",
                    entry.dtype
                );
                let end = offset
                    .checked_add(entry.bytes)
                    .with_context(|| format!("{name} stored host offset"))?;
                let cast = weight_fill_cast(fp16, &entry);
                requests.push(OwnedRead {
                    name: name.clone(),
                    entry: entry.clone(),
                    dest: unsafe { host.as_mut_ptr().add(offset) },
                    dest_len: entry.bytes,
                    cast,
                });
                if entry.dtype == Dtype::BF16 {
                    checks.push(FillCheck {
                        layer,
                        tensor: name.clone(),
                        dtype: fill_element_dtype(cast, entry.dtype),
                        quant: entry.quant,
                        at: offset,
                        bytes: entry.bytes,
                    });
                }
                largest = largest.max(entry.bytes);
                offset = end;
            }
            ensure!(
                offset == host.len(),
                "transformer_blocks.{layer}: pinned copy size"
            );
        }
        let slot_count = used_dense_slots(&dense.plan);
        let slot_bytes = dense.plan.slot_bytes;
        tier = Some(DenseTier::schedule(
            "dit",
            dense,
            &dir,
            requests,
            checks,
            (slot_count, slot_bytes, largest),
        )?);
    }
    Ok((tier, packed))
}

fn require_resident_norms(
    s: &Arc<CudaStream>,
    blocks: &[BlockWeights],
    norm_out: &CudaSlice<bf16>,
    hidden: usize,
) -> Result<()> {
    ensure!(
        norm_out.len() == hidden && pointer(norm_out, s) != 0,
        "norm_out.norm.weight is not device-resident"
    );
    for (layer, block) in blocks.iter().enumerate() {
        for (name, weight) in [("norm1", &block.norm1), ("norm2", &block.norm2)] {
            let owner = weight
                ._owned
                .as_ref()
                .map(|v| (pointer(v, s), v.len() * std::mem::size_of::<bf16>()))
                .or_else(|| weight._arena.as_ref().map(|v| (pointer(v, s), v.len())));
            let bytes = hidden * std::mem::size_of::<bf16>();
            ensure!(
                weight.tensor.span_bytes == bytes as u64
                    && owner.is_some_and(|(base, len)| {
                        weight
                            .tensor
                            .ptr
                            .checked_sub(base)
                            .and_then(|offset| offset.checked_add(bytes as u64))
                            .is_some_and(|end| end <= len as u64)
                    }),
                "transformer_blocks.{layer}.{name}.weight is not device-resident"
            );
        }
    }
    Ok(())
}

fn fuse_cross_block(kernels: &BlockKernels) -> bool {
    #[cfg(test)]
    return !kernels.serial_norm_modulate.get();
    #[cfg(not(test))]
    {
        let _ = kernels;
        true
    }
}

fn scale2_tail(
    blocks: &[BlockWeights],
    layer: usize,
    src: &Scale2Sources,
) -> Result<Option<NormTail>> {
    if blocks[layer].dropped {
        return Ok(None);
    }
    if let Some(next) = (layer + 1..blocks.len()).find(|&i| !blocks[i].dropped) {
        let end = next
            .checked_add(1)
            .and_then(|n| n.checked_mul(src.block_rows))
            .context("modulation table extent")?;
        ensure!(end <= src.block_table_len, "modulation table extent");
        let base = src.table + 2 * (next * src.block_rows) as u64;
        Ok(Some(NormTail {
            weight: blocks[next].norm1.tensor.ptr,
            shift: base,
            scale: base + (2 * src.hidden) as u64,
            index: src.row_pairs,
            stride: 6 * src.hidden,
            entries: src.pairs,
            eps: src.norm_eps,
            arms_norm1: true,
        }))
    } else {
        ensure!(
            src.norm_table_len == src.timesteps as usize * 2 * src.hidden,
            "output-norm table extent"
        );
        Ok(Some(NormTail {
            weight: src.norm_out_weight,
            shift: src.norm_out_table,
            scale: src.norm_out_table + (2 * src.hidden) as u64,
            index: src.row_timesteps,
            stride: 2 * src.hidden,
            entries: src.timesteps,
            eps: src.final_eps,
            arms_norm1: false,
        }))
    }
}

fn forward_block<const LORA: bool>(
    c: &BlockContext<'_>,
    flash: &mut Flash,
    weights: &BlockWeights,
    conditioning: &Conditioning<'_>,
    x: &mut CudaSlice<bf16>,
    work: &mut BlockWork,
) -> Result<()> {
    block_forward::<LORA>(c, flash, weights, conditioning, x, work)
}

#[cfg(test)]
struct SampleTrace {
    video: Vec<f32>,
    audio: Vec<f32>,
    video_velocity: Vec<f32>,
    audio_velocity: Vec<f32>,
}

/// The transformer over one request layout: F32 patch and output projections, BF16 text embedder, norms, refiner
/// blocks and LoRA factors resident; the 50 transformer blocks' matrices placed by `DensePlacement` from the sensed
/// VRAM and host budgets (resident, or device slots fed from pinned host memory or the disk tier).
/// A HyperFlow kept block loads its stored int8, low-rank, or dense factor. A dropped block is identity.
pub(crate) struct Dit {
    ranges: Ranges,
    proj_in: [CudaSlice<f32>; 2],
    audio_proj_in: [CudaSlice<f32>; 2],
    proj_out: [CudaSlice<f32>; 2],
    audio_proj_out: [CudaSlice<f32>; 2],
    context: [CudaSlice<bf16>; 2],
    final_norm: CudaSlice<bf16>,
    norm_out: CudaSlice<bf16>,
    refiners: Vec<BlockWeights>,
    blocks: Vec<BlockWeights>,
    tier: Option<DenseTier>,
    rotary: CudaSlice<bf16>,
    x: CudaSlice<bf16>,
    work: BlockWork,
    flash: Flash,
    text: CudaSlice<bf16>,
    text_work: BlockWork,
    text_flash: Flash,
    scratch: CudaSlice<f32>,
    upcast: crate::backend::gpu::CudaFunction,
    bias: crate::backend::gpu::CudaFunction,
    round: crate::backend::gpu::CudaFunction,
    vision_ops: Arc<CudaModule>,
    euler: crate::backend::gpu::CudaFunction,
    /// Velocity of the generated video rows, `[generated rows, 96]`.
    pub video: CudaSlice<f32>,
    /// Velocity of the audio rows, `[audio rows, 32]`.
    pub audio: CudaSlice<f32>,
    #[cfg(test)]
    trace: Option<Vec<SampleTrace>>,
    #[cfg(test)]
    trace_gate: Option<(
        &'static str,
        Rc<std::cell::RefCell<pipeline::CompositionGate>>,
    )>,
    #[cfg(test)]
    refiner_trace: Option<Vec<bf16>>,
}

fn bind_video_ffn(
    (d, blas): (&Device, &mut Blas),
    (spec, profile, r): (&H3Spec, &FfnBlockProfile, usize),
    (work, text_work, x): (&mut BlockWork, &BlockWork, &CudaSlice<bf16>),
    (transient, pending): (usize, usize),
) -> Result<()> {
    let s = &d.stream;
    let h = spec.hidden;
    let hyperflow = spec.is_hyperflow()?;
    let (free, total) = d.ctx.mem_get_info()?;
    let reserve = (total / 16)
        .checked_add(transient)
        .and_then(|bytes| bytes.checked_add(pending))
        .context("FFN live reserve overflow")?;
    if !hyperflow {
        for (output, input) in [(r, h), (r, spec.ffn), (2 * spec.ffn, r), (h, r)] {
            blas.bind_row_family(crate::backend::setup::LinearShape {
                rows: FFN_CHUNK_ROWS,
                output,
                input,
            })?;
        }
    }
    let budget = d.workspace_budget(free, free, reserve)?;
    let (choices, chosen) = if hyperflow {
        let choices = work.ffn_choices::<false>(blas, spec, profile, budget)?;
        let chosen = FfnPlan::select(&choices, budget)?;
        (choices, chosen)
    } else {
        let choices = work.ffn_choices::<true>(blas, spec, profile, budget)?;
        let chosen = FfnPlan::select(&choices, budget)?;
        (choices, chosen)
    };
    let previous = *choices
        .iter()
        .find(|p| p.chunk == work.chunk)
        .context("main FFN baseline missing")?;
    if work.rows > FFN_CHUNK_ROWS && profile.has_dense_ffn() {
        if hyperflow {
            work.ffn_cost::<false>(
                blas,
                spec,
                profile,
                (work.chunk, previous.storage, previous.allocation),
                true,
            )?;
        } else {
            work.ffn_cost::<true>(
                blas,
                spec,
                profile,
                (work.chunk, previous.storage, previous.allocation),
                true,
            )?;
        }
    }
    let description = |plan: FfnPlan| {
        serde_json::json!({
            "rows":work.rows,"previous_chunk":work.chunk,"chunk":plan.chunk,
            "storage":plan.storage.as_str(),
            "chunks":work.rows.div_ceil(plan.chunk),"tail":work.rows%plan.chunk,
            "new_allocation_bytes":plan.allocation,"estimated_tensor_cost":plan.tensor_cost,
            "estimated_launches_per_block":plan.launches,"previous_tensor_cost":previous.tensor_cost,
            "previous_launches_per_block":previous.launches})
    };
    if crate::backend::diagnostics_enabled() {
        let attention_elems = work.attention_kv.len();
        let full_cap = FfnPlan::full_alias_capacity(attention_elems, spec.ffn)?;
        let half_cap = FfnPlan::half_alias_capacity(attention_elems, spec.ffn)?;
        eprintln!(
            "{}",
            serde_json::json!({"h3_ffn_plan":{
                "workspace_budget":budget,"free_bytes":free,"live_reserve_bytes":reserve,
                "peak_additional_bytes":chosen.allocation+chosen.workspace,
                "lt_workspace_replacement_bytes":chosen.workspace,"main":description(chosen),
                "alias_capacity_rows":full_cap,
                "half_alias_capacity_rows":half_cap,
                "reload_weight_bytes":profile.reload_weight_bytes,
                "device_memory_bytes_per_second":profile.memory_bytes_per_second,
                "refiner":{"rows":text_work.rows,"previous_chunk":text_work.chunk,"chunk":text_work.chunk,
                    "chunks":text_work.rows.div_ceil(text_work.chunk),"tail":text_work.rows%text_work.chunk,
                    "new_allocation_bytes":0,"ordinary_plans":true}}})
        );
    }
    blas.bind_workspace(chosen.workspace)?;
    let residual = (
        pointer(x, s),
        x.len().checked_mul(2).context("residual bytes")?,
    );
    if hyperflow {
        work.bind_ffn::<false>((s, blas), (spec, profile), chosen, residual)?;
        if spec.int8_convrot.is_some() {
            work.product[FF_IN] = crate::convrot::gate_up_product_order(
                d,
                [work.chunk, work.rows % work.chunk],
                (h, 2 * spec.ffn),
            )?;
            let width = spec.heads * spec.head_dim;
            work.plan_rotation(d, spec)?;
            work.qkv_product = crate::convrot::n_fast_product(d, work.rows, (h, width))?;
            work.product[OUT][0] = crate::convrot::n_fast_product(d, work.rows, (width, h))?;
            for (i, rows) in [work.chunk, work.rows % work.chunk].into_iter().enumerate() {
                work.product[FF_OUT][i] = crate::convrot::n_fast_product(d, rows, (spec.ffn, h))?;
            }
            if crate::backend::diagnostics_enabled() {
                eprintln!(
                    "CONVROT_QKV_PRODUCT_SELECT rows={} k={h} n={width} l2_bytes={} kernel={}",
                    work.rows,
                    d.info.l2_bytes,
                    work.qkv_product.symbol_name_for(&d.info.arch)
                );
                eprintln!(
                    "CONVROT_N_FAST_PRODUCTS out={:?} down={:?}",
                    work.product[OUT][0], work.product[FF_OUT]
                );
            }
        }
    } else {
        work.bind_ffn::<true>((s, blas), (spec, profile), chosen, residual)?;
    }
    s.synchronize()?;
    if crate::backend::diagnostics_enabled() {
        let q_raw_ptr = work.attn_ptr(s, work.q_raw_offset());
        let k_raw_ptr = work.attn_ptr(s, work.k_raw_offset());
        eprintln!(
            "{}",
            serde_json::json!({"h3_ffn_storage":{
                "hidden_ptr":work.hidden.ptr,"hidden_shape":work.hidden.shape,"hidden_span_bytes":work.hidden.span_bytes,
                "gated_ptr":work.gated.ptr,"gated_shape":work.gated.shape,"gated_span_bytes":work.gated.span_bytes,
                "attention_kv_ptr":pointer(&work.attention_kv,s),"attention_kv_bytes":2*work.attention_kv.len(),
                "q_raw_ptr":q_raw_ptr,"q_raw_bytes":2*work.attn_stride,
                "k_raw_ptr":k_raw_ptr,"k_raw_bytes":2*work.attn_stride,
                "storage":chosen.storage.as_str(),
                "owned": work.ffn_hidden.is_some() || work.ffn_gated.is_some(),
                "free_after_binding": d.ctx.mem_get_info()?.0}})
        );
    }
    Ok(())
}

type VideoPlacementChooser<'a> = dyn FnMut(
        &DenseSizing,
        &[usize],
        usize,
        &mut dyn FnMut(usize) -> Result<()>,
    ) -> Result<crate::prefill::DensePlacement>
    + 'a;

fn resident_block_names(
    layers: usize,
    plan: Option<&crate::prefill::DensePlacement>,
    name: impl Fn(usize) -> String,
) -> Vec<(usize, String)> {
    (0..layers)
        .filter(|&layer| plan.is_none_or(|plan| plan.slots[layer].is_none()))
        .map(|layer| (layer, name(layer)))
        .collect()
}

fn dense_ring_requests(
    base: &Source<'_>,
    block: &str,
    layout: &MatrixLayout,
    at: u64,
    requests: &mut Vec<ResidentRingRequest>,
) -> Result<()> {
    for (role, &(offset, shape)) in layout {
        let name = format!("{block}.{role}");
        let entry = &base.manifest.entries[&name];
        let expected = 2 * shape[0] as usize * shape[1] as usize;
        ensure!(
            entry.dtype == Dtype::BF16 && entry.bytes == expected,
            "{name}: {:?} {} B does not fill {expected} B",
            entry.dtype,
            entry.bytes
        );
        let destination = at
            .checked_add(u64::try_from(2 * offset)?)
            .context("resident block address overflow")?;
        requests.push(ResidentRingRequest {
            name,
            entry: entry.clone(),
            destination,
            dest_len: entry.bytes,
            cast: weight_fill_cast(base.fp16_weights, entry),
        });
    }
    Ok(())
}

fn preload_resident_dense_storage(
    d: &Device,
    base: &Source<'_>,
    blocks: &[(usize, String)],
    roles: &[&str],
    component: &'static str,
) -> Result<BTreeMap<usize, (MatrixLayout, CudaSlice<bf16>)>> {
    if blocks.is_empty() {
        return Ok(BTreeMap::new());
    }
    let mut eligible = Vec::new();
    let mut specs = Vec::new();
    let mut shards = std::collections::BTreeSet::new();
    for (index, block) in blocks {
        let (layout, elements) = matrix_layout(base.manifest, block, roles)?;
        let mut unquantized = true;
        for role in layout.keys() {
            let name = format!("{block}.{role}");
            let entry = base
                .manifest
                .entries
                .get(&name)
                .with_context(|| format!("manifest lacks {name}"))?;
            if entry.quant.is_some() {
                unquantized = false;
                break;
            }
        }
        if !unquantized {
            continue;
        }
        for role in layout.keys() {
            let name = format!("{block}.{role}");
            let entry = &base.manifest.entries[&name];
            shards.insert(entry.shard.as_str());
            specs.push(ResidentRingSpec {
                src_bytes: entry.bytes,
                cast: weight_fill_cast(base.fp16_weights, entry),
            });
        }
        eligible.push((*index, block.clone(), layout, elements));
    }
    if specs.is_empty() {
        return Ok(BTreeMap::new());
    }
    let plan = plan_resident_ring(component, &base.reader.dir, &specs, shards.len())?;
    if !plan.ring {
        return Ok(BTreeMap::new());
    }
    let s = &d.stream;
    let mut out = BTreeMap::new();
    let mut requests = Vec::with_capacity(specs.len());
    for (index, block, layout, elements) in eligible {
        let storage = unsafe { s.alloc::<bf16>(elements)? };
        let at = pointer(&storage, s);
        dense_ring_requests(base, &block, &layout, at, &mut requests)?;
        out.insert(index, (layout, storage));
    }
    run_resident_ring(d, &base.reader.dir, &requests, &plan)?;
    Ok(out)
}

fn preload_stored_resident_linears(
    d: &Device,
    spec: &H3Spec,
    base: &mut Source<'_>,
    resident_layers: &[usize],
) -> Result<BTreeMap<usize, [BlockLinear; 6]>> {
    if resident_layers.is_empty() {
        return Ok(BTreeMap::new());
    }
    let mut specs = Vec::new();
    let mut shards = std::collections::BTreeSet::new();
    for &layer in resident_layers {
        let block = format!("transformer_blocks.{layer}");
        for role in LINEAR_ROLES {
            let suffix = role.strip_suffix(".weight").context("linear role")?;
            let name = format!("{block}.{suffix}");
            match spec.linear_storage(&name)? {
                LinearStorage::Dense => {
                    let wname = format!("{name}.weight");
                    let _ = factor_shape(base, &wname, Dtype::BF16)?;
                    let entry = &base.manifest.entries[&wname];
                    shards.insert(entry.shard.as_str());
                    specs.push(ResidentRingSpec {
                        src_bytes: entry.bytes,
                        cast: weight_fill_cast(base.fp16_weights, entry),
                    });
                }
                LinearStorage::Int8 { .. } => {
                    let qname = format!("{name}.qweight");
                    let _ = factor_shape(base, &qname, Dtype::I8)?;
                    let entry = &base.manifest.entries[&qname];
                    shards.insert(entry.shard.as_str());
                    specs.push(ResidentRingSpec {
                        src_bytes: entry.bytes,
                        cast: FillCast::Raw,
                    });
                }
                LinearStorage::LowRank { .. } => {
                    for part in ["down.weight", "up.weight"] {
                        let pname = format!("{name}.{part}");
                        let _ = factor_shape(base, &pname, Dtype::BF16)?;
                        let entry = &base.manifest.entries[&pname];
                        shards.insert(entry.shard.as_str());
                        specs.push(ResidentRingSpec {
                            src_bytes: entry.bytes,
                            cast: weight_fill_cast(base.fp16_weights, entry),
                        });
                    }
                }
            }
        }
    }
    let plan = plan_resident_ring("dit-resident", &base.reader.dir, &specs, shards.len())?;
    if !plan.ring {
        return Ok(BTreeMap::new());
    }
    let s = &d.stream;
    let optin = crate::backend::cuda::optin_shared_bytes(s.context())?;
    let mut requests = Vec::with_capacity(specs.len());
    let mut preloaded = BTreeMap::new();
    for &layer in resident_layers {
        let block = format!("transformer_blocks.{layer}");
        let mut linears = Vec::with_capacity(LINEAR_ROLES.len());
        for role in LINEAR_ROLES {
            let suffix = role.strip_suffix(".weight").context("linear role")?;
            let name = format!("{block}.{suffix}");
            let linear = match spec.linear_storage(&name)? {
                LinearStorage::Dense => {
                    let wname = format!("{name}.weight");
                    let (rows, cols) = factor_shape(base, &wname, Dtype::BF16)?;
                    let entry = base.manifest.entries[&wname].clone();
                    ensure!(
                        entry.bytes == 2 * rows * cols,
                        "{wname}: {} B does not match [{rows}, {cols}]",
                        entry.bytes
                    );
                    let owned = unsafe { s.alloc::<bf16>(rows * cols)? };
                    let weight = matrix(&owned, s, rows, cols)?;
                    requests.push(ResidentRingRequest {
                        name: wname,
                        destination: pointer(&owned, s),
                        dest_len: entry.bytes,
                        cast: weight_fill_cast(base.fp16_weights, &entry),
                        entry,
                    });
                    BlockLinear::Dense {
                        weight,
                        owned: Some(owned),
                    }
                }
                LinearStorage::Int8 { group } => {
                    let qname = format!("{name}.qweight");
                    let (rows, cols) = factor_shape(base, &qname, Dtype::I8)?;
                    let group_usize = usize::try_from(group)?;
                    ensure!(
                        group_usize > 0 && cols.is_multiple_of(group_usize),
                        "{name} convrot group {group}"
                    );
                    crate::convrot::ensure_group(group, optin)
                        .with_context(|| format!("{name} convrot group"))?;
                    let entry = base.manifest.entries[&qname].clone();
                    ensure!(
                        entry.bytes == rows * cols,
                        "{qname}: {} B does not match [{rows}, {cols}]",
                        entry.bytes
                    );
                    let wscale = base.vector::<f32>(s, &format!("{name}.wscale"), rows)?;
                    let owned = unsafe { s.alloc::<i8>(rows * cols)? };
                    let qweight = view(
                        &owned,
                        s,
                        0,
                        [u32::try_from(rows)?, u32::try_from(cols)?],
                        [u64::try_from(cols)?, 1],
                    )?;
                    requests.push(ResidentRingRequest {
                        name: qname,
                        destination: pointer(&owned, s),
                        dest_len: entry.bytes,
                        cast: FillCast::Raw,
                        entry,
                    });
                    BlockLinear::Int8 {
                        qweight,
                        wscale,
                        group,
                        owned: Some(owned),
                    }
                }
                LinearStorage::LowRank { rank } => {
                    let down_name = format!("{name}.down.weight");
                    let up_name = format!("{name}.up.weight");
                    let (down_rows, down_cols) = factor_shape(base, &down_name, Dtype::BF16)?;
                    let (up_rows, up_cols) = factor_shape(base, &up_name, Dtype::BF16)?;
                    ensure!(
                        down_rows == rank && up_cols == rank && rank > 0,
                        "{name} low-rank {rank}"
                    );
                    let (pitch, bytes) = low_rank_overread(&down_name, rank, down_cols)?;
                    let elements = pitch
                        .checked_mul(down_cols)
                        .with_context(|| format!("{down_name} low-rank down allocation"))?;
                    let down_entry = base.manifest.entries[&down_name].clone();
                    let stored = rank
                        .checked_mul(down_cols)
                        .with_context(|| format!("{down_name} low-rank down allocation"))?;
                    ensure!(
                        down_entry.bytes == 2 * stored,
                        "{down_name}: {} B does not match [{rank}, {down_cols}]",
                        down_entry.bytes
                    );
                    let down_owned = s.alloc_zeros::<bf16>(elements)?;
                    let base_ptr = pointer(&down_owned, s);
                    let span = u64::try_from(
                        down_owned
                            .len()
                            .checked_mul(2)
                            .context("resident factor bytes")?,
                    )?;
                    let end = base_ptr
                        .checked_add(span)
                        .context("resident factor bytes")?;
                    ensure!(
                        base_ptr
                            .checked_add(u64::try_from(bytes)?)
                            .is_some_and(|stop| stop <= end),
                        "{down_name}: low-rank over-read exceeds the allocation"
                    );
                    let down = matrix(&down_owned, s, pitch, down_cols)?;
                    requests.push(ResidentRingRequest {
                        name: down_name,
                        destination: base_ptr,
                        dest_len: down_entry.bytes,
                        cast: weight_fill_cast(base.fp16_weights, &down_entry),
                        entry: down_entry,
                    });
                    let up_entry = base.manifest.entries[&up_name].clone();
                    ensure!(
                        up_entry.bytes == 2 * up_rows * up_cols,
                        "{up_name}: {} B does not match [{up_rows}, {up_cols}]",
                        up_entry.bytes
                    );
                    let up_owned = unsafe { s.alloc::<bf16>(up_rows * up_cols)? };
                    let up = matrix(&up_owned, s, up_rows, up_cols)?;
                    requests.push(ResidentRingRequest {
                        name: up_name,
                        destination: pointer(&up_owned, s),
                        dest_len: up_entry.bytes,
                        cast: weight_fill_cast(base.fp16_weights, &up_entry),
                        entry: up_entry,
                    });
                    BlockLinear::LowRank {
                        down,
                        up,
                        owned: vec![down_owned, up_owned],
                    }
                }
            };
            linears.push(linear);
        }
        let linears: [BlockLinear; 6] = linears
            .try_into()
            .map_err(|_| anyhow::anyhow!("block linear count"))?;
        preloaded.insert(layer, linears);
    }
    run_resident_ring(d, &base.reader.dir, &requests, &plan)?;
    Ok(preloaded)
}

/// Both comparison stripes are disjoint from the packed output prefix and the input.
#[cfg(feature = "cuda")]
fn check_qualify_views(
    rows: usize,
    input: &Tensor<bf16, 2>,
    output: Tensor<bf16, 2>,
    copies: &[Tensor<bf16, 2>; 2],
) -> Result<Tensor<bf16, 2>> {
    let mut out_view = output.prefix_rows(u32::try_from(rows)?)?;
    ensure!(
        out_view.stride == [u64::from(out_view.shape[1]), 1],
        "dense Lt qualification requires packed output"
    );
    let span = u64::from(out_view.shape[0])
        .checked_mul(u64::from(out_view.shape[1]))
        .and_then(|n| n.checked_mul(std::mem::size_of::<bf16>() as u64))
        .context("dense setup output span overflow")?;
    ensure!(
        span <= out_view.span_bytes,
        "dense setup output span exceeds backing view"
    );
    out_view.span_bytes = span;
    out_view.validate()?;
    crate::backend::cuda::contracts::no_overlap(
        &out_view,
        &copies[0],
        "dense_lt output",
        "reference",
    )?;
    crate::backend::cuda::contracts::no_overlap(&out_view, &copies[1], "dense_lt output", "v_raw")?;
    crate::backend::cuda::contracts::no_overlap(input, &copies[0], "dense_lt input", "reference")?;
    crate::backend::cuda::contracts::no_overlap(input, &copies[1], "dense_lt input", "v_raw")?;
    Ok(out_view)
}

#[cfg(feature = "cuda")]
impl BlockWork {
    fn dense_comparison_views(
        &self,
        stream: &Arc<CudaStream>,
        role: usize,
        rows: usize,
        width: usize,
    ) -> Result<[Tensor<bf16, 2>; 2]> {
        let elements = rows.checked_mul(width).context("dense comparison extent")?;
        let use_gated = role == FF_IN && elements > self.attn_stride.min(self.v_raw.len());
        let available = if use_gated {
            self.gated.validate()?;
            ensure!(
                self.gated.stride == [u64::from(self.gated.shape[1]), 1],
                "dense comparison needs packed gated scratch"
            );
            self.gated.shape.iter().map(|&n| n as usize).product()
        } else {
            self.attn_stride
        };
        let capacity = available.min(self.v_raw.len()).min(elements);
        let stripe_width = width.min(capacity);
        ensure!(stripe_width > 0, "dense comparison has no scratch elements");
        let stripe_rows = capacity / stripe_width;
        let repeat = rows_view(
            &self.v_raw,
            stream,
            0,
            stripe_rows,
            stripe_width,
            stripe_width,
        )?;
        let reference = if use_gated {
            ensure!(
                repeat.span_bytes <= self.gated.span_bytes,
                "dense comparison exceeds gated scratch"
            );
            unsafe {
                Tensor::new(
                    self.gated.ptr,
                    repeat.shape,
                    repeat.stride,
                    repeat.span_bytes,
                )?
            }
        } else {
            self.attn_rows_view(stream, self.k_raw_offset(), stripe_rows, stripe_width)?
        };
        Ok([reference, repeat])
    }
}

impl Dit {
    #[cfg(feature = "cuda")]
    fn qualify_projections(&self, blas: &Blas, table: &AdalnTable) -> Result<()> {
        let work = &self.work;
        let stream = blas.stream();
        let block = self
            .blocks
            .iter()
            .chain(&self.refiners)
            .find(|b| b.storage.is_some())
            .context("MiniMax dense setup requires a resident published block")?;
        let qualify = |role: usize,
                       rows: usize,
                       activation: (&CudaSlice<bf16>, usize),
                       output: Tensor<bf16, 2>|
         -> Result<()> {
            let BlockLinear::Dense { weight, .. } = block.linears[role] else {
                bail!("MiniMax qualification expected a dense projection");
            };
            let width = weight.shape[0] as usize;
            let k = weight.shape[1] as usize;
            let input = rows_view(activation.0, stream, activation.1, rows, k, k)?;
            let copies = work.dense_comparison_views(stream, role, rows, width)?;
            let out_view = check_qualify_views(rows, &input, output, &copies)?;
            blas.bind_dense_projection(
                [weight, input, out_view],
                copies,
                &table.blocks,
                (role == FF_IN).then_some(work.rows % work.chunk),
                qualification_plan_family(blas.bf16_row_family(), role == FF_IN),
            )
        };
        let q = work.attn_rows_view(
            stream,
            work.q_raw_offset(),
            work.rows,
            work.v_raw.len() / work.rows,
        )?;
        qualify(Q, work.rows, (&work.normed, 0), q)?;
        qualify(FF_IN, work.chunk, (&work.normed, 0), work.hidden)?;
        let tail = work.rows % work.chunk;
        if tail > 0 {
            qualify(FF_IN, tail, (&work.normed, 0), work.hidden)?;
        }
        ensure!(
            work.rows > 0 && work.normed.len().is_multiple_of(work.rows),
            "attention-out rows"
        );
        let hidden = work.normed.len() / work.rows;
        let out = rows_view(&work.normed, stream, 0, work.rows, hidden, hidden)?;
        qualify(
            OUT,
            work.rows,
            (&work.attention_kv, work.q_raw_offset()),
            out,
        )?;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn new(
        d: &Device,
        blas: &mut Blas,
        spec: &H3Spec,
        layout: (usize, &crate::minimax_h3::PackedLayout, &AdalnTable),
        base: Source<'_>,
        lora: Option<Source<'_>>,
        (placement, visits): (Placement, usize),
    ) -> Result<Self> {
        Self::with_placement(d, blas, spec, layout, base, lora, (placement, visits, None))
    }

    fn with_placement(
        d: &Device,
        blas: &mut Blas,
        spec: &H3Spec,
        (rank, layout, table): (usize, &crate::minimax_h3::PackedLayout, &AdalnTable),
        mut base: Source<'_>,
        mut lora: Option<Source<'_>>,
        (placement, visits, choose): (Placement, usize, Option<&mut VideoPlacementChooser<'_>>),
    ) -> Result<Self> {
        let hyperflow = spec.is_hyperflow()?;
        ensure!(
            if hyperflow {
                rank == 0 && lora.is_none()
            } else {
                lora.is_some()
            },
            "HyperFlow requires no LoRA and rank0; MiniMax-H3 requires a LoRA source"
        );
        let s = &d.stream;
        let ranges = Ranges::of(layout)?;
        let (h, r) = (spec.hidden, rank);
        let patch = spec.video_row_width();
        let mut pair = |name: &str, n: usize, k: usize| -> Result<[CudaSlice<f32>; 2]> {
            Ok([
                base.tensor(s, &format!("{name}.weight"), n * k)?,
                base.tensor(s, &format!("{name}.bias"), n)?,
            ])
        };
        let proj_in = pair("proj_in", h, patch)?;
        let audio_proj_in = pair("audio_proj_in", h, spec.audio_in_channels)?;
        let proj_out = pair("proj_out", patch, h)?;
        let audio_proj_out = pair("audio_proj_out", spec.audio_in_channels, h)?;
        let context = [
            base.tensor(s, "context_embedder.weight", h * spec.text_dim)?,
            base.tensor(s, "context_embedder.bias", h)?,
        ];
        let final_norm = base.tensor(s, "token_refiner.final_norm.weight", h)?;
        let norm_out = base.tensor(s, "norm_out.norm.weight", h)?;
        let refiner_names: Vec<(usize, String)> = (0..spec.refiner_layers)
            .map(|i| (i, format!("token_refiner.refiner_blocks.{i}")))
            .collect();
        let mut refiner_storage = preload_resident_dense_storage(
            d,
            &base,
            &refiner_names,
            &LINEAR_ROLES,
            "dit-refiners",
        )?;
        let refiners = if hyperflow {
            refiner_names
                .iter()
                .map(|(i, name)| match refiner_storage.remove(i) {
                    Some((layout, storage)) => {
                        let at = pointer(&storage, s);
                        let mut weights = BlockWeights::with_linears::<false>(
                            s,
                            spec,
                            r,
                            name,
                            (at, &layout),
                            &mut base,
                            None,
                        )?;
                        weights.storage = Some(storage);
                        Ok(weights)
                    }
                    None => BlockWeights::resident::<false>(s, spec, r, name, &mut base, None),
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            refiner_names
                .iter()
                .map(|(i, name)| match refiner_storage.remove(i) {
                    Some((layout, storage)) => {
                        let at = pointer(&storage, s);
                        let mut weights = BlockWeights::with_linears::<true>(
                            s,
                            spec,
                            r,
                            name,
                            (at, &layout),
                            &mut base,
                            lora.as_mut(),
                        )?;
                        weights.storage = Some(storage);
                        Ok(weights)
                    }
                    None => {
                        BlockWeights::resident::<true>(s, spec, r, name, &mut base, lora.as_mut())
                    }
                })
                .collect::<Result<Vec<_>>>()?
        };
        blas.prepare_biased(
            u32::try_from(ranges.text)?,
            u32::try_from(h)?,
            u32::try_from(spec.text_dim)?,
            vector(&context[1], s)?,
            LinearBiasMode::BeforeOutputRound,
        )?;
        let mut work = BlockWork::new(s, spec, r, ranges.rows)?;
        let text_work = BlockWork::new(s, spec, r, ranges.text)?;
        if hyperflow {
            work.prepare::<false>(blas, spec)?;
            text_work.prepare::<false>(blas, spec)?;
        } else {
            work.prepare::<true>(blas, spec)?;
            text_work.prepare::<true>(blas, spec)?;
        }
        let flash = Flash::new(
            s.clone(),
            ranges.rows,
            spec.heads,
            spec.heads,
            spec.head_dim,
        )?
        .with_full_single_probability()?;
        let text_flash = Flash::new(
            s.clone(),
            ranges.text,
            spec.heads,
            spec.heads,
            spec.head_dim,
        )?
        .with_full_single_probability()?;
        let generated = ranges.rows - ranges.video_start;
        let scratch_rows = (ranges.condition + generated).max(ranges.audio);
        let x = s.alloc_zeros::<bf16>(ranges.rows * h)?;
        let text = s.alloc_zeros::<bf16>(ranges.text * h)?;
        let scratch = s.alloc_zeros::<f32>(scratch_rows * h)?;
        let video = s.alloc_zeros::<f32>(generated * patch)?;
        let audio = s.alloc_zeros::<f32>(ranges.audio * spec.audio_in_channels)?;
        let rotary = upload_runtime_half(
            s,
            d.info.arch.fp16_stored_half(),
            "rotary",
            &crate::minimax_h3::rotary_table(spec, layout),
        )?;

        let sizing = dense_sizing(base.manifest, spec.layers)?;
        let lora_bytes = if hyperflow {
            0
        } else {
            lora.as_ref()
                .context("MiniMax-H3 LoRA source")?
                .manifest
                .entries
                .iter()
                .filter(|(name, _)| name.starts_with("transformer_blocks."))
                .map(|(_, entry)| entry.bytes)
                .sum::<usize>()
        };
        let mut owned = lora_bytes
            + spec.layers * 2 * (2 * h + 2 * spec.head_dim)
            + sizing.staging
            + sizing.transient;
        if hyperflow {
            let wscale = base
                .manifest
                .entries
                .iter()
                .filter(|(name, entry)| {
                    name.starts_with("transformer_blocks.")
                        && name.ends_with(".wscale")
                        && entry.load
                })
                .try_fold(0usize, |sum, (_, entry)| {
                    sum.checked_add(entry.bytes)
                        .context("HyperFlow wscale bytes")
                })?;
            owned = owned
                .checked_add(wscale)
                .context("HyperFlow wscale bytes")?;
        }
        let ffn_profile = FfnBlockProfile::from_manifest(spec, base.manifest, r, &d.info)?;
        let selected = if let Some(choose) = choose {
            let mut bind_work = |pending| {
                bind_video_ffn(
                    (d, blas),
                    (spec, &ffn_profile, r),
                    (&mut work, &text_work, &x),
                    (0, pending),
                )
            };
            Some(if hyperflow {
                let page = stored_allocation_granularity(d)?;
                let (_, owned) = stored_allocation_costs(base.manifest, spec, page, owned)?;
                let charged = (0..spec.layers)
                    .map(|layer| stored_layer_charge(base.manifest, layer, page))
                    .collect::<Result<Vec<_>>>()?;
                choose(&sizing, &charged, owned, &mut bind_work)?
            } else {
                choose(&sizing, &sizing.layers, owned, &mut bind_work)?
            })
        } else {
            None
        };
        let resident = selected.is_some();
        let (tier, blocks) = if hyperflow {
            let (tier, packed) = place_stored_layers(
                d,
                &mut base,
                spec,
                &sizing,
                owned,
                (placement, visits, selected),
            )?;
            #[cfg(test)]
            trace_placement_pool(d, "after_streaming_slots")?;
            base.pack_vectors(s, spec)?;
            let dropped = spec
                .dropped_blocks
                .as_deref()
                .context("HyperFlow dropped blocks")?;
            let resident_layers: Vec<usize> = (0..packed.len())
                .filter(|layer| {
                    !dropped.contains(layer)
                        && !tier
                            .as_ref()
                            .is_some_and(|tier| tier.dense.plan.slots[*layer].is_some())
                })
                .collect();
            let mut preloaded =
                preload_stored_resident_linears(d, spec, &mut base, &resident_layers)?;
            let mut blocks = Vec::with_capacity(spec.layers);
            for (layer, factors) in packed.iter().enumerate() {
                #[cfg(test)]
                let allocation_before = d.ctx.mem_get_info()?.0;
                if dropped.contains(&layer) {
                    blocks.push(BlockWeights::identity(s, spec, &mut base, layer)?);
                    #[cfg(test)]
                    eprintln!(
                        "{}",
                        serde_json::json!({"h3_allocation_block": {
                            "layer": layer, "dropped": true,
                            "free_before": allocation_before,
                            "free_after": d.ctx.mem_get_info()?.0,
                            "synchronized": false
                        }})
                    );
                    continue;
                }
                let name = format!("transformer_blocks.{layer}");
                let bytes = sizing.layers[layer];
                let slot = match tier.as_ref().map(|tier| &tier.dense) {
                    Some(streaming) if streaming.plan.slots[layer].is_some() => Some((
                        streaming.pointer(layer, 0, bytes)?,
                        factors.as_slice(),
                        streaming.plan.slot_bytes,
                    )),
                    _ => None,
                };
                let block = match preloaded.remove(&layer) {
                    Some(linears) => BlockWeights::with_linears_ready::<false>(
                        s, spec, 0, &name, linears, &mut base, None,
                    )?,
                    None => BlockWeights::stored(s, spec, &name, &mut base, slot)?,
                };
                blocks.push(block);
                #[cfg(test)]
                eprintln!(
                    "{}",
                    serde_json::json!({"h3_allocation_block": {
                        "layer": layer, "dropped": false,
                        "resident": slot.is_none(), "logical_matrix_bytes": bytes,
                        "free_before": allocation_before,
                        "free_after": d.ctx.mem_get_info()?.0,
                        "synchronized": false
                    }})
                );
            }
            #[cfg(test)]
            trace_placement_pool(d, "after_stored_blocks")?;
            (tier, blocks)
        } else {
            let tier = if let Some(selected) = selected {
                bind_layers(
                    StageLayers {
                        component: "dit",
                        source_layers: &sizing.source_layers,
                        roles: &LINEAR_ROLES,
                        visits: Some(visits),
                        workers: dense_supply_workers(&base.reader.dir, base.manifest)?,
                    },
                    d,
                    &mut base,
                    selected,
                    |layer| format!("transformer_blocks.{layer}"),
                )?
            } else {
                place_layers(
                    "dit",
                    d,
                    &mut base,
                    (
                        &sizing.layers,
                        &sizing.source_layers,
                        sizing.largest,
                        owned,
                        0,
                    ),
                    (placement, visits),
                    |layer| format!("transformer_blocks.{layer}"),
                    &LINEAR_ROLES,
                )?
                .tier
            };
            let resident_names = resident_block_names(
                sizing.layers.len(),
                tier.as_ref().map(|tier| &tier.dense.plan),
                |layer| format!("transformer_blocks.{layer}"),
            );
            let mut resident_storage = preload_resident_dense_storage(
                d,
                &base,
                &resident_names,
                &LINEAR_ROLES,
                "dit-resident",
            )?;
            let mut blocks = Vec::with_capacity(spec.layers);
            for (layer, &bytes) in sizing.layers.iter().enumerate() {
                let name = format!("transformer_blocks.{layer}");
                let slot = match tier.as_ref().map(|tier| &tier.dense) {
                    Some(streaming) if streaming.plan.slots[layer].is_some() => {
                        Some(streaming.pointer(layer, 0, bytes)?)
                    }
                    _ => None,
                };
                blocks.push(match slot {
                    Some(slot) => BlockWeights::streamed::<true>(
                        s,
                        spec,
                        r,
                        &name,
                        slot,
                        &mut base,
                        lora.as_mut(),
                    )?,
                    None => match resident_storage.remove(&layer) {
                        Some((layout, storage)) => {
                            let at = pointer(&storage, s);
                            let mut weights = BlockWeights::with_linears::<true>(
                                s,
                                spec,
                                r,
                                &name,
                                (at, &layout),
                                &mut base,
                                lora.as_mut(),
                            )?;
                            weights.storage = Some(storage);
                            weights
                        }
                        None => BlockWeights::resident::<true>(
                            s,
                            spec,
                            r,
                            &name,
                            &mut base,
                            lora.as_mut(),
                        )?,
                    },
                });
            }
            (tier, blocks)
        };
        if !resident {
            bind_video_ffn(
                (d, blas),
                (spec, &ffn_profile, r),
                (&mut work, &text_work, &x),
                (sizing.transient, 0),
            )?;
        }
        let vision = cubin::module(s.context(), "vision_ops")?;
        let vision_ops = Arc::clone(&vision);
        #[cfg(test)]
        if let Some((layout, buffer)) = &base.vectors {
            let expected = base
                .vector_bytes
                .as_ref()
                .context("vector arena upload bytes missing")?;
            ensure!(
                s.clone_dtoh(buffer.as_ref())?.as_slice() == expected.as_slice(),
                "RUNNER_FAIL vector arena upload changed a byte"
            );
            eprintln!(
                "{}",
                serde_json::json!({"h3_vector_arena": {
                    "tensors": layout.offsets.len(), "storage_bytes": layout.bytes,
                    "logical_bytes": layout.offsets.values().map(|(_, bytes, _)| bytes).sum::<usize>(),
                    "alignment": 256, "device_allocations": 1, "upload_byte_differences": 0
                }})
            );
        }
        require_resident_norms(s, &blocks, &norm_out, h)?;
        let dit = Self {
            ranges,
            proj_in,
            audio_proj_in,
            proj_out,
            audio_proj_out,
            context,
            final_norm,
            norm_out,
            refiners,
            blocks,
            tier,
            rotary,
            x,
            work,
            flash,
            text,
            text_work,
            text_flash,
            scratch,
            upcast: vision.load_function("vision_upcast_f32")?,
            bias: vision.load_function("vision_bias_f32")?,
            round: vision.load_function("vision_affine_cast_bf16")?,
            vision_ops,
            euler: cubin::module(s.context(), "flow")?.load_function("euler_blend_f32")?,
            video,
            audio,
            #[cfg(test)]
            trace: None,
            #[cfg(test)]
            trace_gate: None,
            #[cfg(test)]
            refiner_trace: None,
        };
        #[cfg(feature = "cuda")]
        if !hyperflow && !d.info.arch.fp16_stored_half() {
            dit.qualify_projections(blas, table)?;
        }
        #[cfg(not(feature = "cuda"))]
        let _ = table;
        Ok(dit)
    }

    /// `x = r * x + (1 - r) * (x + (1 - t) * v)` over `count` F32 latents at element `offset` of `x`, from grid
    /// points `k` and `k + 1`.
    fn euler(
        &self,
        s: &Arc<CudaStream>,
        (x, offset, count): (&CudaSlice<f32>, usize, usize),
        v: &CudaSlice<f32>,
        grid: &crate::minimax_h3::Schedule,
        k: usize,
    ) -> Result<()> {
        ensure!(
            v.len() == count && offset + count <= x.len(),
            "Euler extent"
        );
        let step = 1.0f32 - grid.timesteps[k];
        let ratio = grid.sigmas[k + 1] / grid.sigmas[k];
        unsafe {
            s.launch_builder(&self.euler)
                .arg(&(pointer(x, s) + 4 * offset as u64))
                .arg(&pointer(v, s))
                .arg(&(count as u64))
                .arg(&step)
                .arg(&ratio)
                .arg(&(1.0f32 - ratio))
                .launch(flat(count))?;
        }
        Ok(())
    }

    /// The sampling chain in place on `[video rows, 96]` and `[audio rows, 32]` F32 latents: per evaluation of
    /// `plan`, the forward, then the Euler step of the generated video rows on the video grid and of every audio row
    /// on the audio grid; conditioning video rows stay fixed.
    pub(crate) fn sample(
        &mut self,
        c: &BlockContext<'_>,
        adaln: (&AdalnTable, &AdalnPlan),
        (video_grid, audio_grid): (&crate::minimax_h3::Schedule, &crate::minimax_h3::Schedule),
        (video, audio): (&CudaSlice<f32>, &CudaSlice<f32>),
        text: &CudaSlice<bf16>,
    ) -> Result<()> {
        let (table, plan) = adaln;
        let s = c.s;
        let patch = c.spec.video_row_width();
        let counts = (
            u32::try_from(plan.pairs.len())?,
            u32::try_from(plan.timesteps.len())?,
        );
        ensure!(
            plan.row_pairs.len() == video_grid.timesteps.len()
                && plan.row_pairs.len() == audio_grid.timesteps.len(),
            "plan and grids differ in evaluations"
        );
        let condition = self.ranges.condition;
        let generated = self.ranges.rows - self.ranges.video_start;
        for k in 0..plan.row_pairs.len() {
            #[cfg(test)]
            if let Some((case, _)) = &self.trace_gate {
                println!(
                    "HYPERFLOW_FORWARD case={case} phase=free step={k} state=START utc={}",
                    pipeline::composition_stamp()?
                );
            }
            let row_pairs = s.clone_htod(&plan.row_pairs[k])?;
            let row_timesteps = s.clone_htod(&plan.row_timesteps[k])?;
            self.evaluate(
                c,
                table,
                counts,
                &StepInputs {
                    video,
                    audio,
                    text,
                    row_pairs: &row_pairs,
                    row_timesteps: &row_timesteps,
                },
                k == 0,
            )?;
            self.euler(
                s,
                (video, condition * patch, generated * patch),
                &self.video,
                video_grid,
                k,
            )?;
            self.euler(s, (audio, 0, audio.len()), &self.audio, audio_grid, k)?;
            #[cfg(test)]
            if let Some(trace) = &mut self.trace {
                trace.push(SampleTrace {
                    video: s.clone_dtoh(video)?,
                    audio: s.clone_dtoh(audio)?,
                    video_velocity: s.clone_dtoh(&self.video)?,
                    audio_velocity: s.clone_dtoh(&self.audio)?,
                });
                if let Some((case, gate)) = &self.trace_gate {
                    gate.borrow_mut().sample_step(
                        case,
                        k,
                        trace.last().context("Runner FAIL free trace missing")?,
                    )?;
                }
            }
        }
        s.synchronize()?;
        Ok(())
    }
    /// Joins the streaming fills and reports whether the placement keeps every layer off the
    /// disk tier (the hoist guard).
    pub(crate) fn hoist_ready(&mut self) -> Result<bool> {
        match self.tier.as_mut() {
            Some(tier) => {
                tier.ready()?;
                Ok(tier.dense.plan.disk_bytes == 0)
            }
            None => Ok(true),
        }
    }

    fn refine_text(&mut self, c: &BlockContext<'_>, text: &CudaSlice<bf16>) -> Result<()> {
        let (s, spec, r) = (c.s, c.spec, self.ranges);
        let h = spec.hidden;
        c.blas.linear_biased(
            matrix(&self.context[0], s, h, spec.text_dim)?,
            vector(&self.context[1], s)?,
            matrix(text, s, r.text, spec.text_dim)?,
            &mut TensorMut(matrix(&self.text, s, r.text, h)?),
            LinearBiasMode::BeforeOutputRound,
        )?;
        for refiner in &self.refiners {
            if spec.is_hyperflow()? {
                forward_block::<false>(
                    c,
                    &mut self.text_flash,
                    refiner,
                    &Conditioning::Plain,
                    &mut self.text,
                    &mut self.text_work,
                )?;
            } else {
                forward_block::<true>(
                    c,
                    &mut self.text_flash,
                    refiner,
                    &Conditioning::Plain,
                    &mut self.text,
                    &mut self.text_work,
                )?;
            }
        }
        c.kernels.rms_norm_f32(
            s,
            NormRows {
                input: pointer(&self.text, s),
                weight: pointer(&self.final_norm, s),
                output: pointer(&self.x, s),
                rows: r.text,
                dim: h,
                threads: HIDDEN_NORM_THREADS,
                eps: spec.final_norm_eps,
            },
        )
    }

    /// One teacher-forced evaluation; the velocities land in `self.video` and `self.audio`.
    #[cfg(test)]
    pub(crate) fn step(
        &mut self,
        c: &BlockContext<'_>,
        adaln: &AdalnTable,
        (pairs, timesteps): (u32, u32),
        inputs: &StepInputs<'_>,
    ) -> Result<()> {
        self.evaluate(c, adaln, (pairs, timesteps), inputs, true)
    }

    fn evaluate(
        &mut self,
        c: &BlockContext<'_>,
        adaln: &AdalnTable,
        (pairs, timesteps): (u32, u32),
        inputs: &StepInputs<'_>,
        refine_text: bool,
    ) -> Result<()> {
        if let Some(tier) = self.tier.as_mut() {
            tier.ready()?;
        }
        let (s, spec, r) = (c.s, c.spec, self.ranges);
        let h = spec.hidden;
        let video_rows = r.condition + (r.rows - r.video_start);
        let patch = spec.video_row_width();
        ensure!(
            inputs.video.len() == video_rows * patch
                && inputs.audio.len() == r.audio * spec.audio_in_channels
                && inputs.text.len() == r.text * spec.text_dim
                && inputs.row_pairs.len() == r.rows
                && inputs.row_timesteps.len() == r.rows,
            "evaluation inputs differ from the layout"
        );
        let count = r.text * h;
        if refine_text {
            self.refine_text(c, inputs.text)?;
            s.memcpy_dtod(&self.x.slice(..count), &mut self.text.slice_mut(..count))?;
        } else {
            s.memcpy_dtod(&self.text.slice(..count), &mut self.x.slice_mut(..count))?;
        }
        #[cfg(test)]
        if self.trace.is_some() {
            let prefix = s.clone_dtoh(&self.x.slice(..count))?;
            if refine_text {
                self.refiner_trace = Some(prefix);
            } else {
                let reference = self
                    .refiner_trace
                    .as_ref()
                    .context("missing refined text prefix")?;
                ensure!(
                    prefix
                        .iter()
                        .map(|w| w.to_bits())
                        .eq(reference.iter().map(|w| w.to_bits())),
                    "restored text prefix differs from the first evaluation"
                );
            }
        }
        projection(
            c.s,
            c.blas,
            &self.bias,
            &self.proj_in,
            (inputs.video, 0),
            (&self.scratch, video_rows),
        )?;
        let scratch = pointer(&self.scratch, s);
        round_into(
            s,
            &self.round,
            &self.x,
            scratch,
            r.text * h,
            r.condition * h,
            (c.kernels.fp16_store, &self.vision_ops),
        )?;
        round_into(
            s,
            &self.round,
            &self.x,
            scratch + 4 * (r.condition * h) as u64,
            r.video_start * h,
            (video_rows - r.condition) * h,
            (c.kernels.fp16_store, &self.vision_ops),
        )?;
        projection(
            c.s,
            c.blas,
            &self.bias,
            &self.audio_proj_in,
            (inputs.audio, 0),
            (&self.scratch, r.audio),
        )?;
        round_into(
            s,
            &self.round,
            &self.x,
            scratch,
            r.audio_start * h,
            r.audio * h,
            (c.kernels.fp16_store, &self.vision_ops),
        )?;

        let block_rows = 6 * h * pairs as usize;
        let sources = Scale2Sources {
            hidden: h,
            block_rows,
            pairs,
            timesteps,
            norm_eps: spec.norm_eps,
            final_eps: spec.final_norm_eps,
            table: pointer(&adaln.blocks, s),
            block_table_len: adaln.blocks.len(),
            norm_out_weight: pointer(&self.norm_out, s),
            norm_out_table: pointer(&adaln.norm_out, s),
            norm_table_len: adaln.norm_out.len(),
            row_pairs: pointer(inputs.row_pairs, s),
            row_timesteps: pointer(inputs.row_timesteps, s),
        };
        let fuse = fuse_cross_block(c.kernels);
        let mut fused_norm_out = false;
        self.work.skip_norm1 = false;
        for layer in 0..self.blocks.len() {
            if let Some(tier) = self.tier.as_mut() {
                tier.ready()?.begin(layer, s)?;
            }
            let modulation = Modulation {
                table: &adaln.blocks,
                offset: layer * block_rows,
                entries: pairs,
                index: inputs.row_pairs,
            };
            let tail = if fuse {
                scale2_tail(&self.blocks, layer, &sources)?
            } else {
                None
            };
            fused_norm_out |= tail.as_ref().is_some_and(|tail| !tail.arms_norm1);
            let conditioning = Conditioning::Modulated {
                rotary: &self.rotary,
                modulation: &modulation,
            };
            if spec.is_hyperflow()? {
                block_forward_tail::<false>(
                    c,
                    &mut self.flash,
                    &self.blocks[layer],
                    &conditioning,
                    &mut self.x,
                    &mut self.work,
                    tail,
                )?;
            } else {
                block_forward_tail::<true>(
                    c,
                    &mut self.flash,
                    &self.blocks[layer],
                    &conditioning,
                    &mut self.x,
                    &mut self.work,
                    tail,
                )?;
            }
            if let Some(tier) = self.tier.as_mut() {
                tier.ready()?.end(layer, s)?;
            }
        }
        if !fused_norm_out {
            let normed = pointer(&self.work.normed, s);
            ensure!(
                adaln.norm_out.len() == timesteps as usize * 2 * h,
                "output-norm table extent"
            );
            let table = pointer(&adaln.norm_out, s);
            c.kernels.rms_norm_modulate_f32(
                s,
                NormRows {
                    input: pointer(&self.x, s),
                    weight: pointer(&self.norm_out, s),
                    output: normed,
                    rows: r.rows,
                    dim: h,
                    threads: HIDDEN_NORM_THREADS,
                    eps: spec.final_norm_eps,
                },
                ModulateRows {
                    data: normed,
                    shift: table,
                    scale: table + 2 * h as u64,
                    index: pointer(inputs.row_timesteps, s),
                    rows: r.rows,
                    dim: h,
                    stride: 2 * h,
                    entries: timesteps,
                },
            )?;
        }
        let generated = r.rows - r.video_start;
        upcast_from(
            s,
            &self.upcast,
            &self.work.normed,
            &self.scratch,
            r.video_start * h,
            generated * h,
            (c.kernels.fp16_store, &self.vision_ops),
        )?;
        projection(
            c.s,
            c.blas,
            &self.bias,
            &self.proj_out,
            (&self.scratch, 0),
            (&self.video, generated),
        )?;
        upcast_from(
            s,
            &self.upcast,
            &self.work.normed,
            &self.scratch,
            r.audio_start * h,
            r.audio * h,
            (c.kernels.fp16_store, &self.vision_ops),
        )?;
        projection(
            c.s,
            c.blas,
            &self.bias,
            &self.audio_proj_out,
            (&self.scratch, 0),
            (&self.audio, r.audio),
        )?;
        Ok(())
    }
}

/// Block geometry of an image transformer. `audio_in_channels` is 0.
fn image_block_spec(spec: &ImageSpec) -> H3Spec {
    H3Spec {
        hidden: spec.hidden,
        heads: spec.heads,
        head_dim: spec.head_dim,
        layers: spec.layers,
        refiner_layers: spec.refiner_layers,
        ffn: spec.ffn,
        in_channels: spec.in_channels,
        audio_in_channels: 0,
        patch: spec.patch,
        text_dim: spec.text_dim,
        freq_dim: spec.freq_dim,
        time_hidden: spec.time_hidden,
        time_dim: spec.time_dim,
        rope_freq_dim: spec.rope_freq_dim,
        rope_theta: spec.rope_theta,
        norm_eps: spec.norm_eps,
        qk_norm_eps: spec.qk_norm_eps,
        final_norm_eps: spec.final_norm_eps,
        hyperflow_gate: None,
        dropped_blocks: None,
        lowrank_ranks: None,
        int8_convrot: None,
    }
}

/// One image evaluation: patchified image rows `[image rows, 96]` in F32 (references first), text states
/// `[text rows, text_dim]` in BF16, and the AdaLN pair and timestep of every packed row.
pub(crate) struct ImageStepInputs<'a> {
    pub image: &'a CudaSlice<f32>,
    pub text: &'a CudaSlice<bf16>,
    pub row_pairs: &'a CudaSlice<u32>,
    pub row_timesteps: &'a CudaSlice<u32>,
}

/// Image transformer over one `[text | reference | generated]` layout. No audio projection and no LoRA. Six F32
/// `pdd_proj_out` heads; head `k` is evaluation `k`. The block matrices are placed by `DensePlacement`.
struct ImageWide {
    x: CudaSlice<f32>,
    #[cfg(feature = "cuda")]
    text: CudaSlice<f32>,
    /// `[max_abs, alpha, beta]`. Beta stays 0.
    #[cfg(feature = "cuda")]
    scale: CudaSlice<f32>,
}

pub(crate) struct ImageDit {
    text_rows: usize,
    image_rows: usize,
    reference_rows: usize,
    row_width: usize,
    wide: Option<ImageWide>,
    proj_in: [CudaSlice<f32>; 2],
    heads: Vec<[CudaSlice<f32>; 2]>,
    context: [CudaSlice<bf16>; 2],
    final_norm: CudaSlice<bf16>,
    norm_out: CudaSlice<bf16>,
    refiners: Vec<BlockWeights>,
    blocks: Vec<BlockWeights>,
    tier: Option<DenseTier>,
    #[cfg(test)]
    placement: PlacementFacts,
    rotary: CudaSlice<bf16>,
    x: CudaSlice<bf16>,
    work: BlockWork,
    flash: Flash,
    text: CudaSlice<bf16>,
    text_work: BlockWork,
    text_flash: Flash,
    scratch: CudaSlice<f32>,
    /// Velocity of every image row, `[image rows, 96]`, references first.
    pub velocity: CudaSlice<f32>,
    upcast: crate::backend::gpu::CudaFunction,
    bias: crate::backend::gpu::CudaFunction,
    round: crate::backend::gpu::CudaFunction,
    vision_ops: Arc<CudaModule>,
    euler: crate::backend::gpu::CudaFunction,
}

type ImageCaptured<'a> = (Option<&'a mut Vec<Vec<f32>>>, Option<&'a [Vec<f32>]>);

type ImagePlacementChooser<'a> = dyn FnMut(
        &DenseSizing,
        usize,
        &mut dyn FnMut(usize) -> Result<FfnPlan>,
    ) -> Result<(crate::prefill::DensePlacement, usize, FfnPlan)>
    + 'a;

enum ImagePlacement<'a> {
    Single(Placement, usize),
    Resident(usize, &'a mut ImagePlacementChooser<'a>),
}

impl ImageDit {
    pub(crate) fn new(
        d: &Device,
        blas: &mut Blas,
        (spec, image): (&H3Spec, &ImageSpec),
        layout: &ImageLayout,
        dir: &Path,
        manifest: &TensorManifest,
        (placement, visits): (Placement, usize),
    ) -> Result<Self> {
        Self::with_placement(
            d,
            blas,
            (spec, image),
            layout,
            dir,
            manifest,
            ImagePlacement::Single(placement, visits),
        )
    }

    fn resident(
        d: &Device,
        blas: &mut Blas,
        specs: (&H3Spec, &ImageSpec),
        layout: &ImageLayout,
        source: (&Path, &TensorManifest),
        visits: usize,
        choose: &mut ImagePlacementChooser<'_>,
    ) -> Result<Self> {
        Self::with_placement(
            d,
            blas,
            specs,
            layout,
            source.0,
            source.1,
            ImagePlacement::Resident(visits, choose),
        )
    }

    fn with_placement(
        d: &Device,
        blas: &mut Blas,
        (spec, image): (&H3Spec, &ImageSpec),
        layout: &ImageLayout,
        dir: &Path,
        manifest: &TensorManifest,
        placement: ImagePlacement<'_>,
    ) -> Result<Self> {
        ensure!(
            image_block_spec(image) == *spec,
            "image block geometry differs from the image spec"
        );
        let s = &d.stream;
        let text_rows = layout.text_indices.len();
        let image_rows = layout.image_indices.len();
        let rows = layout.rows();
        let reference_rows = layout.reference_rows;
        ensure!(
            text_rows > 0
                && image_rows > reference_rows
                && text_rows + image_rows == rows
                && layout
                    .text_indices
                    .iter()
                    .enumerate()
                    .all(|(i, &row)| row as usize == i)
                && layout
                    .image_indices
                    .iter()
                    .enumerate()
                    .all(|(i, &row)| row as usize == text_rows + i),
            "image layout is not [text | reference | generated]"
        );
        let mut base = Source::new(dir, manifest, d.info.arch.fp16_stored_half());
        let (h, row_width) = (spec.hidden, image.row_width());
        let proj_in = [
            base.tensor(s, "proj_in.weight", h * row_width)?,
            base.tensor(s, "proj_in.bias", h)?,
        ];
        let mut heads = Vec::with_capacity(image.pdd_heads);
        for head in 0..image.pdd_heads {
            let name = format!("pdd_proj_out.{head}");
            heads.push([
                base.tensor(s, &format!("{name}.weight"), row_width * h)?,
                base.tensor(s, &format!("{name}.bias"), row_width)?,
            ]);
        }
        let context = [
            base.tensor(s, "context_embedder.weight", h * spec.text_dim)?,
            base.tensor(s, "context_embedder.bias", h)?,
        ];
        let final_norm = base.tensor(s, "token_refiner.final_norm.weight", h)?;
        let norm_out = base.tensor(s, "norm_out.norm.weight", h)?;
        let refiners = (0..spec.refiner_layers)
            .map(|i| {
                BlockWeights::resident::<false>(
                    s,
                    spec,
                    0,
                    &format!("token_refiner.refiner_blocks.{i}"),
                    &mut base,
                    None,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let wide_residual = d.info.arch.fp16_stored_half();
        if !wide_residual {
            blas.prepare_biased(
                u32::try_from(text_rows)?,
                u32::try_from(h)?,
                u32::try_from(spec.text_dim)?,
                vector(&context[1], s)?,
                LinearBiasMode::BeforeOutputRound,
            )?;
        }
        let mut work = BlockWork::new(s, spec, 0, rows)?;
        work.prepare::<false>(blas, spec)?;
        let mut text_work = BlockWork::new(s, spec, 0, text_rows)?;
        text_work.prepare::<false>(blas, spec)?;
        let wide_storage = if wide_residual {
            work.wide = Some(s.alloc_zeros::<f32>(rows * h)?);
            text_work.wide = Some(s.alloc_zeros::<f32>(text_rows * h)?);
            Some(ImageWide {
                x: s.alloc_zeros::<f32>(rows * h)?,
                #[cfg(feature = "cuda")]
                text: s.alloc_zeros::<f32>(text_rows * h)?,
                #[cfg(feature = "cuda")]
                scale: s.alloc_zeros::<f32>(3)?,
            })
        } else {
            None
        };
        let flash = Flash::new(s.clone(), rows, spec.heads, spec.heads, spec.head_dim)?
            .with_full_single_probability()?;
        let text_flash = Flash::new(s.clone(), text_rows, spec.heads, spec.heads, spec.head_dim)?
            .with_full_single_probability()?;
        let x = s.alloc_zeros::<bf16>(if wide_residual { 0 } else { rows * h })?;
        let text = s.alloc_zeros::<bf16>(if wide_residual { 0 } else { text_rows * h })?;
        let scratch = s.alloc_zeros::<f32>(image_rows * h)?;
        let velocity = s.alloc_zeros::<f32>(image_rows * row_width)?;
        let rotary = upload_runtime_half(
            s,
            d.info.arch.fp16_stored_half(),
            "image_rotary",
            &rotary_rows(spec.rope_freq_dim, spec.rope_theta, &layout.position_ids),
        )?;
        let sizing = dense_sizing(manifest, spec.layers)?;
        let owned =
            spec.layers * 2 * (2 * h + 2 * spec.head_dim) + sizing.staging + sizing.transient;
        let name = |layer| format!("transformer_blocks.{layer}");
        let ffn_profile = FfnBlockProfile::from_manifest(spec, manifest, 0, &d.info)?;
        let bind_ffn = |work: &mut BlockWork, blas: &mut Blas, budget| -> Result<FfnPlan> {
            let choices = work.ffn_choices::<false>(blas, spec, &ffn_profile, budget)?;
            let plan = FfnPlan::select(&choices, budget)?;
            blas.bind_workspace(plan.workspace)?;
            let residual = match &wide_storage {
                Some(wide) => (
                    pointer(&wide.x, s),
                    wide.x.len().checked_mul(4).context("residual bytes")?,
                ),
                None => (
                    pointer(&x, s),
                    x.len().checked_mul(2).context("residual bytes")?,
                ),
            };
            work.bind_ffn::<false>((s, blas), (spec, &ffn_profile), plan, residual)?;
            Ok(plan)
        };
        let (placed, device_after, prepared_ffn) = match placement {
            ImagePlacement::Single(mode, visits) => (
                place_layers(
                    "dit",
                    d,
                    &mut base,
                    (
                        &sizing.layers,
                        &sizing.source_layers,
                        sizing.largest,
                        owned,
                        0,
                    ),
                    (mode, visits),
                    name,
                    &LINEAR_ROLES,
                )?,
                0,
                None,
            ),
            ImagePlacement::Resident(visits, choose) => {
                let (plan, device_after, chosen) = choose(&sizing, owned, &mut |later| {
                    let (free, total) = d.ctx.mem_get_info()?;
                    let reserved = (total / 16)
                        .checked_add(later)
                        .context("resident image FFN reserve overflow")?;
                    let budget = d.workspace_budget(free, free, reserved)?;
                    bind_ffn(&mut work, blas, budget)
                })?;
                #[cfg(test)]
                let facts = {
                    let (free, total) = d.ctx.mem_get_info()?;
                    PlacementFacts {
                        free_bytes: free,
                        total_bytes: total,
                        owned_bytes: owned,
                        largest_bytes: sizing.largest,
                        host_available_bytes: None,
                        device_budget: plan.resident_bytes + 2 * plan.slot_bytes,
                        host_budget: plan.host_bytes,
                    }
                };
                let tier = bind_layers(
                    StageLayers {
                        component: "dit",
                        source_layers: &sizing.source_layers,
                        roles: &LINEAR_ROLES,
                        visits: Some(visits),
                        workers: dense_supply_workers(&base.reader.dir, base.manifest)?,
                    },
                    d,
                    &mut base,
                    plan,
                    name,
                )?;
                (
                    PlacedLayers {
                        tier,
                        #[cfg(test)]
                        facts,
                    },
                    device_after,
                    Some(chosen),
                )
            }
        };
        #[cfg(test)]
        let placement_facts = placed.facts;
        let tier = placed.tier;
        let mut blocks = Vec::with_capacity(spec.layers);
        for (layer, &bytes) in sizing.layers.iter().enumerate() {
            let name = format!("transformer_blocks.{layer}");
            let slot = match tier.as_ref().map(|tier| &tier.dense) {
                Some(streaming) if streaming.plan.slots[layer].is_some() => {
                    Some(streaming.pointer(layer, 0, bytes)?)
                }
                _ => None,
            };
            blocks.push(match slot {
                Some(slot) => {
                    BlockWeights::streamed::<false>(s, spec, 0, &name, slot, &mut base, None)?
                }
                None => BlockWeights::resident::<false>(s, spec, 0, &name, &mut base, None)?,
            });
        }
        let (free, total) = d.ctx.mem_get_info()?;
        let chosen = match prepared_ffn {
            Some(plan) => {
                let reserve = (total / 16)
                    .checked_add(sizing.transient)
                    .and_then(|n| n.checked_add(device_after))
                    .context("FFN live reserve overflow")?;
                d.workspace_budget(free, free, reserve)?;
                plan
            }
            None => bind_ffn(
                &mut work,
                blas,
                d.workspace_budget(free, free, sizing.transient)?,
            )?,
        };
        s.synchronize()?;
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({
                    "h3_image_ffn_plan": {
                        "rows": rows,
                        "chunk": chosen.chunk,
                        "allocation": chosen.allocation,
                        "workspace": chosen.workspace,
                    }
                })
            );
        }
        let vision = cubin::module(s.context(), "vision_ops")?;
        let vision_ops = Arc::clone(&vision);
        require_resident_norms(s, &blocks, &norm_out, h)?;
        #[cfg(feature = "cuda")]
        if wide_residual {
            blas.prepare_biased_f32(
                u32::try_from(text_rows)?,
                u32::try_from(h)?,
                u32::try_from(spec.text_dim)?,
                vector(&context[1], s)?,
            )?;
            text_work.prepare_wide(blas, spec)?;
        }
        Ok(Self {
            text_rows,
            image_rows,
            reference_rows,
            row_width,
            wide: wide_storage,
            proj_in,
            heads,
            context,
            final_norm,
            norm_out,
            refiners,
            blocks,
            tier,
            #[cfg(test)]
            placement: placement_facts,
            rotary,
            x,
            work,
            flash,
            text,
            text_work,
            text_flash,
            scratch,
            velocity,
            upcast: vision.load_function("vision_upcast_f32")?,
            bias: vision.load_function("vision_bias_f32")?,
            round: vision.load_function("vision_affine_cast_bf16")?,
            vision_ops,
            euler: cubin::module(s.context(), "flow")?.load_function("euler_blend_f32")?,
        })
    }

    pub(crate) fn sample_host(
        &mut self,
        context: &BlockContext<'_>,
        modulation: (&AdalnTable, &AdalnPlan),
        schedule: &ImageSchedule,
        (rows, text): (&[f32], &[bf16]),
        captured: ImageCaptured<'_>,
    ) -> Result<Vec<f32>> {
        let mut image_rows = context.s.clone_htod(rows)?;
        let text = context.s.clone_htod(text)?;
        self.sample(
            context,
            modulation,
            schedule,
            &mut image_rows,
            &text,
            captured,
        )?;
        let out = context.s.clone_dtoh(&image_rows)?;
        ensure!(
            out.len() == rows.len() && out.iter().all(|v| v.is_finite()),
            "non-finite image sample"
        );
        Ok(out)
    }

    /// `x = r * x + (1 - r) * (x + sigma * v)` on the generated image rows. Reference rows stay put.
    fn euler(
        &self,
        s: &Arc<CudaStream>,
        image: &CudaSlice<f32>,
        schedule: &ImageSchedule,
        k: usize,
    ) -> Result<()> {
        let width = self.row_width;
        let offset = self.reference_rows * width;
        let count = (self.image_rows - self.reference_rows) * width;
        ensure!(
            k + 1 < schedule.sigmas.len()
                && offset + count <= image.len()
                && offset + count <= self.velocity.len(),
            "image Euler extent"
        );
        let sigma = schedule.sigmas[k];
        let sigma_next = schedule.sigmas[k + 1];
        ensure!(sigma > 0.0 && sigma_next >= 0.0, "image sigma {sigma}");
        let ratio = sigma_next / sigma;
        unsafe {
            s.launch_builder(&self.euler)
                .arg(&(pointer(image, s) + 4 * offset as u64))
                .arg(&(pointer(&self.velocity, s) + 4 * offset as u64))
                .arg(&(count as u64))
                .arg(&sigma)
                .arg(&ratio)
                .arg(&(1.0f32 - ratio))
                .launch(flat(count))?;
        }
        Ok(())
    }

    /// One evaluation. Head `head` writes the velocity of every image row into `self.velocity`.
    pub(crate) fn step(
        &mut self,
        c: &BlockContext<'_>,
        adaln: &AdalnTable,
        (pairs, timesteps): (u32, u32),
        head: usize,
        inputs: &ImageStepInputs<'_>,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        if self.wide.is_some() {
            return self.step_wide(c, adaln, (pairs, timesteps), head, inputs);
        }
        #[cfg(not(feature = "cuda"))]
        if self.wide.is_some() {
            bail!("sm75 F32 residual is CUDA-only");
        }
        if let Some(tier) = self.tier.as_mut() {
            tier.ready()?;
        }
        let (s, spec) = (c.s, c.spec);
        let h = spec.hidden;
        let (text_rows, image_rows, rows) = (
            self.text_rows,
            self.image_rows,
            self.text_rows + self.image_rows,
        );
        ensure!(
            head < self.heads.len()
                && inputs.image.len() == image_rows * self.row_width
                && inputs.text.len() == text_rows * spec.text_dim
                && inputs.row_pairs.len() == rows
                && inputs.row_timesteps.len() == rows,
            "image evaluation inputs differ from the layout"
        );
        c.blas.linear_biased(
            matrix(&self.context[0], s, h, spec.text_dim)?,
            vector(&self.context[1], s)?,
            matrix(inputs.text, s, text_rows, spec.text_dim)?,
            &mut TensorMut(matrix(&self.text, s, text_rows, h)?),
            LinearBiasMode::BeforeOutputRound,
        )?;
        for refiner in &self.refiners {
            block_forward::<false>(
                c,
                &mut self.text_flash,
                refiner,
                &Conditioning::Plain,
                &mut self.text,
                &mut self.text_work,
            )?;
        }
        c.kernels.rms_norm_f32(
            s,
            NormRows {
                input: pointer(&self.text, s),
                weight: pointer(&self.final_norm, s),
                output: pointer(&self.x, s),
                rows: text_rows,
                dim: h,
                threads: HIDDEN_NORM_THREADS,
                eps: spec.final_norm_eps,
            },
        )?;
        projection(
            c.s,
            c.blas,
            &self.bias,
            &self.proj_in,
            (inputs.image, 0),
            (&self.scratch, image_rows),
        )?;
        round_into(
            s,
            &self.round,
            &self.x,
            pointer(&self.scratch, s),
            text_rows * h,
            image_rows * h,
            (c.kernels.fp16_store, &self.vision_ops),
        )?;
        let block_rows = 6 * h * pairs as usize;
        let sources = Scale2Sources {
            hidden: h,
            block_rows,
            pairs,
            timesteps,
            norm_eps: spec.norm_eps,
            final_eps: spec.final_norm_eps,
            table: pointer(&adaln.blocks, s),
            block_table_len: adaln.blocks.len(),
            norm_out_weight: pointer(&self.norm_out, s),
            norm_out_table: pointer(&adaln.norm_out, s),
            norm_table_len: adaln.norm_out.len(),
            row_pairs: pointer(inputs.row_pairs, s),
            row_timesteps: pointer(inputs.row_timesteps, s),
        };
        let fuse = fuse_cross_block(c.kernels);
        let mut fused_norm_out = false;
        self.work.skip_norm1 = false;
        for layer in 0..self.blocks.len() {
            if let Some(tier) = self.tier.as_mut() {
                tier.ready()?.begin(layer, s)?;
            }
            let modulation = Modulation {
                table: &adaln.blocks,
                offset: layer * block_rows,
                entries: pairs,
                index: inputs.row_pairs,
            };
            let tail = if fuse {
                scale2_tail(&self.blocks, layer, &sources)?
            } else {
                None
            };
            fused_norm_out |= tail.as_ref().is_some_and(|tail| !tail.arms_norm1);
            block_forward_tail::<false>(
                c,
                &mut self.flash,
                &self.blocks[layer],
                &Conditioning::Modulated {
                    rotary: &self.rotary,
                    modulation: &modulation,
                },
                &mut self.x,
                &mut self.work,
                tail,
            )?;
            if let Some(tier) = self.tier.as_mut() {
                tier.ready()?.end(layer, s)?;
            }
        }
        if !fused_norm_out {
            let normed = pointer(&self.work.normed, s);
            ensure!(
                adaln.norm_out.len() == timesteps as usize * 2 * h,
                "output-norm table extent"
            );
            let table = pointer(&adaln.norm_out, s);
            c.kernels.rms_norm_modulate_f32(
                s,
                NormRows {
                    input: pointer(&self.x, s),
                    weight: pointer(&self.norm_out, s),
                    output: normed,
                    rows,
                    dim: h,
                    threads: HIDDEN_NORM_THREADS,
                    eps: spec.final_norm_eps,
                },
                ModulateRows {
                    data: normed,
                    shift: table,
                    scale: table + 2 * h as u64,
                    index: pointer(inputs.row_timesteps, s),
                    rows,
                    dim: h,
                    stride: 2 * h,
                    entries: timesteps,
                },
            )?;
        }
        upcast_from(
            s,
            &self.upcast,
            &self.work.normed,
            &self.scratch,
            text_rows * h,
            image_rows * h,
            (c.kernels.fp16_store, &self.vision_ops),
        )?;
        projection(
            c.s,
            c.blas,
            &self.bias,
            &self.heads[head],
            (&self.scratch, 0),
            (&self.velocity, image_rows),
        )?;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn step_wide(
        &mut self,
        c: &BlockContext<'_>,
        adaln: &AdalnTable,
        (pairs, timesteps): (u32, u32),
        head: usize,
        inputs: &ImageStepInputs<'_>,
    ) -> Result<()> {
        if let Some(tier) = self.tier.as_mut() {
            tier.ready()?;
        }
        let (s, spec) = (c.s, c.spec);
        let h = spec.hidden;
        let (text_rows, image_rows, rows) = (
            self.text_rows,
            self.image_rows,
            self.text_rows + self.image_rows,
        );
        ensure!(
            head < self.heads.len()
                && inputs.image.len() == image_rows * self.row_width
                && inputs.text.len() == text_rows * spec.text_dim
                && inputs.row_pairs.len() == rows
                && inputs.row_timesteps.len() == rows,
            "image evaluation inputs differ from the layout"
        );
        let (text_residual, packed, scale) = {
            let wide = self.wide.as_ref().context("sm75 F32 residual")?;
            (
                pointer(&wide.text, s),
                pointer(&wide.x, s),
                pointer(&wide.scale, s),
            )
        };
        let arm = |work: &mut BlockWork, residual: u64| -> Result<()> {
            let out = pointer(work.wide.as_ref().context("sm75 F32 output buffer")?, s);
            work.wide_launch = Some(WideResidual {
                x: residual,
                out,
                max_abs: scale,
                alpha: scale + 4,
                beta: scale + 8,
            });
            Ok(())
        };
        arm(&mut self.text_work, text_residual)?;
        c.blas.linear_biased_f32(
            matrix(&self.context[0], s, h, spec.text_dim)?,
            vector(&self.context[1], s)?,
            matrix(inputs.text, s, text_rows, spec.text_dim)?,
            &mut TensorMut(f32_matrix(text_residual, text_rows, h)?),
        )?;
        for refiner in &self.refiners {
            block_forward::<false>(
                c,
                &mut self.text_flash,
                refiner,
                &Conditioning::Plain,
                &mut self.text,
                &mut self.text_work,
            )?;
        }
        c.kernels.rms_f32_store(
            s,
            NormRows {
                input: text_residual,
                weight: pointer(&self.final_norm, s),
                output: packed,
                rows: text_rows,
                dim: h,
                threads: HIDDEN_NORM_THREADS,
                eps: spec.final_norm_eps,
            },
        )?;
        projection(
            c.s,
            c.blas,
            &self.bias,
            &self.proj_in,
            (inputs.image, 0),
            (&self.scratch, image_rows),
        )?;
        {
            let count = image_rows
                .checked_mul(h)
                .context("image residual elements")?;
            let bytes = count.checked_mul(4).context("image residual bytes")?;
            let dst = packed
                .checked_add(u64::try_from(
                    text_rows
                        .checked_mul(h)
                        .and_then(|n| n.checked_mul(4))
                        .context("packed image offset")?,
                )?)
                .context("packed image pointer")?;
            let src = pointer(&self.scratch, s);
            ensure!(self.scratch.len() == count, "image residual copy extent");
            unsafe { crate::backend::cuda::copy::dtod_raw(dst, src, bytes, s) }?;
        }
        arm(&mut self.work, packed)?;
        let block_rows = 6 * h * pairs as usize;
        let sources = Scale2Sources {
            hidden: h,
            block_rows,
            pairs,
            timesteps,
            norm_eps: spec.norm_eps,
            final_eps: spec.final_norm_eps,
            table: pointer(&adaln.blocks, s),
            block_table_len: adaln.blocks.len(),
            norm_out_weight: pointer(&self.norm_out, s),
            norm_out_table: pointer(&adaln.norm_out, s),
            norm_table_len: adaln.norm_out.len(),
            row_pairs: pointer(inputs.row_pairs, s),
            row_timesteps: pointer(inputs.row_timesteps, s),
        };
        let fuse = fuse_cross_block(c.kernels);
        let mut fused_norm_out = false;
        self.work.skip_norm1 = false;
        for layer in 0..self.blocks.len() {
            if let Some(tier) = self.tier.as_mut() {
                tier.ready()?.begin(layer, s)?;
            }
            let modulation = Modulation {
                table: &adaln.blocks,
                offset: layer * block_rows,
                entries: pairs,
                index: inputs.row_pairs,
            };
            let tail = if fuse {
                scale2_tail(&self.blocks, layer, &sources)?
            } else {
                None
            };
            fused_norm_out |= tail.as_ref().is_some_and(|tail| !tail.arms_norm1);
            block_forward_tail::<false>(
                c,
                &mut self.flash,
                &self.blocks[layer],
                &Conditioning::Modulated {
                    rotary: &self.rotary,
                    modulation: &modulation,
                },
                &mut self.x,
                &mut self.work,
                tail,
            )?;
            if let Some(tier) = self.tier.as_mut() {
                tier.ready()?.end(layer, s)?;
            }
        }
        if !fused_norm_out {
            let normed = pointer(&self.work.normed, s);
            ensure!(
                adaln.norm_out.len() == timesteps as usize * 2 * h,
                "output-norm table extent"
            );
            let table = pointer(&adaln.norm_out, s);
            c.kernels.rms_wide_mod(
                s,
                NormRows {
                    input: packed,
                    weight: pointer(&self.norm_out, s),
                    output: normed,
                    rows,
                    dim: h,
                    threads: HIDDEN_NORM_THREADS,
                    eps: spec.final_norm_eps,
                },
                ModulateRows {
                    data: normed,
                    shift: table,
                    scale: table + 2 * h as u64,
                    index: pointer(inputs.row_timesteps, s),
                    rows,
                    dim: h,
                    stride: 2 * h,
                    entries: timesteps,
                },
            )?;
        }
        upcast_from(
            s,
            &self.upcast,
            &self.work.normed,
            &self.scratch,
            text_rows * h,
            image_rows * h,
            (c.kernels.fp16_store, &self.vision_ops),
        )?;
        projection(
            c.s,
            c.blas,
            &self.bias,
            &self.heads[head],
            (&self.scratch, 0),
            (&self.velocity, image_rows),
        )?;
        Ok(())
    }

    /// Six published evaluations. `image` is updated in place on the generated rows; reference rows stay put.
    /// `captured.0`, when present, receives the generated rows after each Euler update.
    /// `captured.1`, when present, replaces `image` before evaluation k.
    pub(crate) fn sample(
        &mut self,
        c: &BlockContext<'_>,
        adaln: (&AdalnTable, &AdalnPlan),
        schedule: &ImageSchedule,
        image: &mut CudaSlice<f32>,
        text: &CudaSlice<bf16>,
        captured: ImageCaptured<'_>,
    ) -> Result<()> {
        let (mut trace, entering) = captured;
        let (table, plan) = adaln;
        let s = c.s;
        ensure!(
            plan.row_pairs.len() == schedule.timesteps.len()
                && schedule.sigmas.len() == schedule.timesteps.len() + 1,
            "image plan and schedule differ"
        );
        if let Some(steps) = trace.as_deref() {
            ensure!(steps.is_empty(), "image step trace is not empty");
        }
        if let Some(steps) = entering {
            ensure!(
                steps.len() == plan.row_pairs.len()
                    && steps.iter().all(|rows| {
                        rows.len() == image.len() && rows.iter().all(|value| value.is_finite())
                    }),
                "image entering rows"
            );
        }
        let counts = (
            u32::try_from(plan.pairs.len())?,
            u32::try_from(plan.timesteps.len())?,
        );
        for k in 0..plan.row_pairs.len() {
            if let Some(steps) = entering {
                s.memcpy_htod(&steps[k], image)?;
            }
            let row_pairs = s.clone_htod(&plan.row_pairs[k])?;
            let row_timesteps = s.clone_htod(&plan.row_timesteps[k])?;
            self.step(
                c,
                table,
                counts,
                k,
                &ImageStepInputs {
                    image,
                    text,
                    row_pairs: &row_pairs,
                    row_timesteps: &row_timesteps,
                },
            )?;
            self.euler(s, image, schedule, k)?;
            if let Some(steps) = trace.as_deref_mut() {
                let width = self.row_width;
                let offset = self.reference_rows * width;
                let count = (self.image_rows - self.reference_rows) * width;
                let full = s.clone_dtoh(image)?;
                ensure!(offset + count <= full.len(), "image step trace extent");
                let rows = full[offset..offset + count].to_vec();
                ensure!(rows.iter().all(|v| v.is_finite()), "non-finite image step");
                steps.push(rows);
            }
        }
        s.synchronize()?;
        Ok(())
    }
}

/// Roles of a Qwen3-VL decoder layer's matrices in manifest name order; `mlp.gate_proj` and `mlp.up_proj` are
/// adjacent, so one `[2 * ffn, hidden]` view projects both.
const TEXT_ROLES: [&str; 7] = [
    "mlp.down_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_proj.weight",
    "self_attn.v_proj.weight",
];

/// One Qwen3-VL decoder layer: matrices as views into `storage` or a dense streaming slot, norms owned.
pub(crate) struct TextLayer {
    input_norm: CudaSlice<bf16>,
    post_norm: CudaSlice<bf16>,
    q_norm: CudaSlice<bf16>,
    k_norm: CudaSlice<bf16>,
    q: Tensor<bf16, 2>,
    k: Tensor<bf16, 2>,
    v: Tensor<bf16, 2>,
    o: Tensor<bf16, 2>,
    gate_up: Tensor<bf16, 2>,
    down: Tensor<bf16, 2>,
    storage: Option<CudaSlice<bf16>>,
}

impl TextLayer {
    fn new(
        s: &Arc<CudaStream>,
        block: &str,
        (hidden, head_dim): (usize, usize),
        slot: Option<u64>,
        preloaded: Option<(MatrixLayout, CudaSlice<bf16>)>,
        base: &mut Source<'_>,
    ) -> Result<Self> {
        let (layout, at, storage) = match (slot, preloaded) {
            (Some(_), Some(_)) => bail!("{block}: streamed layer has resident storage"),
            (Some(at), None) => (
                matrix_layout(base.manifest, block, &TEXT_ROLES)?.0,
                at,
                None,
            ),
            (None, Some((layout, owned))) => (layout, pointer(&owned, s), Some(owned)),
            (None, None) => {
                let (layout, elements) = matrix_layout(base.manifest, block, &TEXT_ROLES)?;
                let mut owned = s.alloc_zeros::<bf16>(elements)?;
                for (role, (offset, shape)) in &layout {
                    let count = shape[0] as usize * shape[1] as usize;
                    base.fill(
                        s,
                        &format!("{block}.{role}"),
                        &mut owned.slice_mut(*offset..offset + count),
                    )?;
                }
                (layout, pointer(&owned, s), Some(owned))
            }
        };
        let view = |offset: usize, shape: [u32; 2]| unsafe {
            Tensor::new(
                at + 2 * offset as u64,
                shape,
                [u64::from(shape[1]), 1],
                2 * u64::from(shape[0]) * u64::from(shape[1]),
            )
        };
        let role = |name: &str| -> Result<Tensor<bf16, 2>> {
            let (offset, shape) = layout[name];
            view(offset, shape)
        };
        let (gate, gate_shape) = layout["mlp.gate_proj.weight"];
        let (up, up_shape) = layout["mlp.up_proj.weight"];
        ensure!(
            gate_shape == up_shape && up == gate + gate_shape[0] as usize * gate_shape[1] as usize,
            "{block}: gate and up projections are not adjacent"
        );
        let norm = |base: &mut Source<'_>, name: &str, n: usize| {
            base.tensor::<bf16>(s, &format!("{block}.{name}.weight"), n)
        };
        let mut layer = Self {
            input_norm: norm(base, "input_layernorm", hidden)?,
            post_norm: norm(base, "post_attention_layernorm", hidden)?,
            q_norm: norm(base, "self_attn.q_norm", head_dim)?,
            k_norm: norm(base, "self_attn.k_norm", head_dim)?,
            q: role("self_attn.q_proj.weight")?,
            k: role("self_attn.k_proj.weight")?,
            v: role("self_attn.v_proj.weight")?,
            o: role("self_attn.o_proj.weight")?,
            gate_up: view(gate, [2 * gate_shape[0], gate_shape[1]])?,
            down: role("mlp.down_proj.weight")?,
            storage: None,
        };
        layer.storage = storage;
        Ok(layer)
    }
}

/// Conditioner input over `rows` prompt rows: the BF16 input embeddings `[rows, hidden]` with the image rows already
/// spliced, the deepstack features added to the image rows after decoder layers `0..deepstack.len()`
/// (`[image rows, hidden]` each, image runs in order), the image runs as `(first row, rows)`, and the BF16 mRoPE
/// table `[rows, head_dim]` (cosines, then sines).
pub(crate) struct ConditionerInput<'a> {
    pub embeds: &'a [bf16],
    pub deepstack: &'a [CudaSlice<bf16>],
    pub runs: &'a [(usize, usize)],
    pub rope: &'a [bf16],
}

/// The Qwen3-VL conditioner text decoder: layers `0..layers.len()` of the published checkpoint, placed through
/// dense streaming; the output is the residual after the last layer (`hidden_states[layers]`). Activations are
/// allocated before the placement is derived; `media` bytes stay unplaced for the vision request.
pub(crate) struct Conditioner {
    hidden: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    ffn: usize,
    eps: f32,
    capacity: usize,
    layers: Vec<TextLayer>,
    tier: Option<DenseTier>,
    kernels: BlockKernels,
    flash: Flash,
    x: CudaSlice<bf16>,
    normed: CudaSlice<bf16>,
    q: CudaSlice<bf16>,
    k: CudaSlice<bf16>,
    v: CudaSlice<bf16>,
    keys: CudaSlice<bf16>,
    values: CudaSlice<bf16>,
    attention: CudaSlice<bf16>,
    gate_up: CudaSlice<bf16>,
    gated: CudaSlice<bf16>,
    rope: CudaSlice<bf16>,
    fp16_rope: bool,
}

impl Conditioner {
    pub(super) fn layer_sizes(
        manifest: &TensorManifest,
        layers: usize,
    ) -> Result<(Vec<usize>, usize)> {
        let mut bytes = vec![0usize; layers];
        let mut largest = 0usize;
        for entry in manifest.entries.values() {
            if let Some(layer) = entry.layer
                && entry.load
                && entry.shape.len() == 2
            {
                let layer = layer as usize;
                ensure!(layer < layers, "manifest loads decoder layer {layer}");
                bytes[layer] += entry.bytes;
                largest = largest.max(entry.bytes);
            }
        }
        Ok((bytes, largest))
    }

    pub(super) fn resident_fixed_bytes(
        device: &Device,
        spec: &crate::model_spec::ModelSpec,
        (layers, capacity): (usize, usize),
    ) -> Result<usize> {
        let (hidden, d, ffn) = (
            spec.hidden as usize,
            spec.head_dim as usize,
            spec.intermediate as usize,
        );
        let heads = spec.q_heads as usize;
        let kv = spec.kv_heads as usize;
        let widths = 2 * hidden + d + 2 * heads * d + 4 * kv * d + 3 * ffn;
        let norm = layers * 2 * (2 * hidden + 2 * d);
        let flash = Flash::workspace(&device.stream, capacity, heads, d, capacity)?;
        capacity
            .checked_mul(2 * widths)
            .and_then(|n| n.checked_add(norm))
            .and_then(|n| n.checked_add(flash))
            .context("conditioner fixed device extent overflow")
    }

    pub(crate) fn new(
        d: &Device,
        spec: &crate::model_spec::ModelSpec,
        (layers, capacity, media): (usize, usize, usize),
        base: Source<'_>,
        placement: Placement,
        requests: usize,
    ) -> Result<Self> {
        Self::with_plan(
            d,
            spec,
            (layers, capacity, media),
            base,
            (placement, None),
            requests,
        )
    }

    pub(super) fn with_plan(
        d: &Device,
        spec: &crate::model_spec::ModelSpec,
        (layers, capacity, media): (usize, usize, usize),
        mut base: Source<'_>,
        (placement, plan): (Placement, Option<(crate::prefill::DensePlacement, usize)>),
        requests: usize,
    ) -> Result<Self> {
        ensure!(
            spec.architecture == crate::model_spec::Architecture::Qwen3Vl
                && layers <= spec.layers.len(),
            "conditioner needs Qwen3-VL with at least {layers} decoder layers"
        );
        let s = &d.stream;
        let (hidden, head_dim, ffn) = (
            spec.hidden as usize,
            spec.head_dim as usize,
            spec.intermediate as usize,
        );
        let (q_heads, kv_heads) = (spec.q_heads as usize, spec.kv_heads as usize);
        let name = |layer: usize| format!("model.language_model.layers.{layer}");
        let (bytes, largest) = Self::layer_sizes(base.manifest, layers)?;
        let rows = |width: usize| s.alloc_zeros::<bf16>(capacity * width);
        let (x, normed, rope) = (rows(hidden)?, rows(hidden)?, rows(head_dim)?);
        let (q, attention) = (rows(q_heads * head_dim)?, rows(q_heads * head_dim)?);
        let (k, v) = (rows(kv_heads * head_dim)?, rows(kv_heads * head_dim)?);
        let (keys, values) = (rows(kv_heads * head_dim)?, rows(kv_heads * head_dim)?);
        let (gate_up, gated) = (rows(2 * ffn)?, rows(ffn)?);
        let flash = Flash::new(s.clone(), capacity, q_heads, kv_heads, head_dim)?;
        let owned = layers * 2 * (2 * hidden + 2 * head_dim);
        let visits = crate::prefill::placement_visits(1, requests)?;
        let one_shot = plan.is_none() && requests == 1;
        let tier = if let Some((plan, workers)) = plan {
            bind_layers(
                StageLayers {
                    component: "conditioner",
                    source_layers: &bytes,
                    roles: &TEXT_ROLES,
                    visits: Some(visits),
                    workers,
                },
                d,
                &mut base,
                plan,
                name,
            )?
        } else {
            place_layers(
                "conditioner",
                d,
                &mut base,
                (&bytes, &bytes, largest, owned, media),
                (placement, visits),
                name,
                &TEXT_ROLES,
            )?
            .tier
        };
        let mut preloaded = if one_shot {
            let resident =
                resident_block_names(layers, tier.as_ref().map(|tier| &tier.dense.plan), name);
            preload_resident_dense_storage(
                d,
                &base,
                &resident,
                &TEXT_ROLES,
                "conditioner-resident",
            )?
        } else {
            BTreeMap::new()
        };
        let mut text_layers = Vec::with_capacity(layers);
        for (layer, &layer_bytes) in bytes.iter().enumerate() {
            let slot = match tier.as_ref().map(|tier| &tier.dense) {
                Some(streaming) if streaming.plan.slots[layer].is_some() => {
                    Some(streaming.pointer(layer, 0, layer_bytes)?)
                }
                _ => None,
            };
            text_layers.push(TextLayer::new(
                s,
                &name(layer),
                (hidden, head_dim),
                slot,
                preloaded.remove(&layer),
                &mut base,
            )?);
        }
        Ok(Self {
            hidden,
            q_heads,
            kv_heads,
            head_dim,
            ffn,
            eps: spec.rms_eps,
            capacity,
            layers: text_layers,
            tier,
            kernels: BlockKernels::new(d)?,
            flash,
            x,
            normed,
            q,
            k,
            v,
            keys,
            values,
            attention,
            gate_up,
            gated,
            rope,
            fp16_rope: d.info.arch.fp16_stored_half(),
        })
    }

    /// Binds the fixed GEMM plans of every decoder-layer shape at `rows`.
    pub(crate) fn prepare(&self, blas: &Blas, rows: usize) -> Result<()> {
        let (h, q, kv, f) = (
            self.hidden,
            self.q_heads * self.head_dim,
            self.kv_heads * self.head_dim,
            self.ffn,
        );
        for (output, input) in [(q, h), (kv, h), (h, q), (2 * f, h), (h, f)] {
            blas.prepare_fixed(
                u32::try_from(rows)?,
                u32::try_from(output)?,
                u32::try_from(input)?,
            )?;
        }
        Ok(())
    }

    /// Runs every decoder layer on `input` and returns the residual after layer `tap - 1` for each `tap`, in order.
    pub(crate) fn forward(
        &mut self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        input: &ConditionerInput<'_>,
        taps: &[usize],
    ) -> Result<Vec<Vec<bf16>>> {
        if let Some(tier) = self.tier.as_mut() {
            tier.ready()?;
        }
        let (h, d) = (self.hidden, self.head_dim);
        let (qw, kvw) = (self.q_heads * d, self.kv_heads * d);
        ensure!(
            !input.embeds.is_empty() && input.embeds.len().is_multiple_of(h),
            "embedding extent"
        );
        let rows = input.embeds.len() / h;
        ensure!(
            rows <= self.capacity,
            "{rows} rows exceed capacity {}",
            self.capacity
        );
        ensure!(input.rope.len() == rows * d, "mRoPE table extent");
        let image_rows: usize = input.runs.iter().map(|&(_, n)| n).sum();
        ensure!(
            input.runs.iter().all(|&(first, n)| first + n <= rows)
                && input.deepstack.len() <= self.layers.len()
                && input.deepstack.iter().all(|f| f.len() == image_rows * h),
            "image runs or deepstack features differ from the prompt"
        );
        ensure!(
            taps.iter()
                .all(|&tap| (1..=self.layers.len()).contains(&tap)),
            "taps outside 1..={}",
            self.layers.len()
        );
        s.memcpy_htod(input.embeds, &mut self.x.slice_mut(..rows * h))?;
        let mut converted_rope = Vec::new();
        let rope = if self.fp16_rope {
            converted_rope.extend_from_slice(input.rope);
            crate::tensors::bf16_table_to_runtime_half("conditioner_rope", &mut converted_rope)?;
            converted_rope.as_slice()
        } else {
            input.rope
        };
        s.memcpy_htod(rope, &mut self.rope.slice_mut(..rows * d))?;
        let rows_i = i32::try_from(rows)?;
        let linear = |weight: Tensor<bf16, 2>,
                      x: &CudaSlice<bf16>,
                      k: usize,
                      y: &CudaSlice<bf16>,
                      n: usize|
         -> Result<()> {
            blas.linear_typed(
                crate::op_contract::ExecutionPhase::Prefill,
                crate::backend::cuda::linear::LinearWeightRef::Bf16(weight),
                rows_view(x, s, 0, rows, k, k)?,
                &mut TensorMut(rows_view(y, s, 0, rows, n, n)?),
            )
        };
        let kernels = &self.kernels;
        let norm = |input: &CudaSlice<bf16>,
                    weight: &CudaSlice<bf16>,
                    output: &CudaSlice<bf16>,
                    (rows, dim, threads): (usize, usize, u32)|
         -> Result<()> {
            kernels.rms_norm(
                s,
                NormRows {
                    input: pointer(input, s),
                    weight: pointer(weight, s),
                    output: pointer(output, s),
                    rows,
                    dim,
                    threads,
                    eps: self.eps,
                },
            )
        };
        let residual = |residual: u64, update: u64, count: usize| -> Result<()> {
            kernels.prepare_fp16_store(s, &kernels.norm_module)?;
            unsafe {
                s.launch_builder(&kernels.residual)
                    .arg(&residual)
                    .arg(&update)
                    .arg(&i32::try_from(count)?)
                    .launch(flat(count / 8))?;
            }
            kernels.finish_fp16_store(s, &kernels.norm_module, "residual")
        };
        let mut tapped = Vec::with_capacity(taps.len());
        let x = pointer(&self.x, s);
        let normed = pointer(&self.normed, s);
        for (index, layer) in self.layers.iter().enumerate() {
            if let Some(tier) = self.tier.as_mut() {
                tier.ready()?.begin(index, s)?;
            }
            norm(
                &self.x,
                &layer.input_norm,
                &self.normed,
                (rows, h, HIDDEN_NORM_THREADS),
            )?;
            linear(layer.q, &self.normed, h, &self.attention, qw)?;
            linear(layer.k, &self.normed, h, &self.keys, kvw)?;
            linear(layer.v, &self.normed, h, &self.v, kvw)?;
            norm(
                &self.attention,
                &layer.q_norm,
                &self.q,
                (rows * self.q_heads, d, HEAD_NORM_THREADS),
            )?;
            norm(
                &self.keys,
                &layer.k_norm,
                &self.k,
                (rows * self.kv_heads, d, HEAD_NORM_THREADS),
            )?;
            // q rotates in place; k and v land head-major [kv_heads, rows, head_dim] in keys and values.
            kernels.prepare_fp16_store(s, &kernels.rope_module)?;
            unsafe {
                s.launch_builder(&kernels.rotary)
                    .arg(&pointer(&self.q, s))
                    .arg(&pointer(&self.k, s))
                    .arg(&pointer(&self.v, s))
                    .arg(&pointer(&self.keys, s))
                    .arg(&pointer(&self.values, s))
                    .arg(&pointer(&self.rope, s))
                    .arg(&0i32)
                    .arg(&rows_i)
                    .arg(&i32::try_from(self.q_heads)?)
                    .arg(&i32::try_from(self.kv_heads)?)
                    .arg(&i32::try_from(d)?)
                    .arg(&i32::try_from(d)?)
                    .arg(&rows_i)
                    .launch(flat(rows * (self.q_heads + self.kv_heads) * d))?;
            }
            kernels.finish_fp16_store(s, &kernels.rope_module, "qk")?;
            self.flash.run(
                &self.q,
                qw,
                &self.keys,
                &self.values,
                &mut self.attention,
                Shape {
                    rows,
                    start: 0,
                    q_heads: self.q_heads,
                    kv_heads: self.kv_heads,
                    capacity: rows,
                    head_dim: d,
                    causal: true,
                    window_left: None,
                },
            )?;
            linear(layer.o, &self.attention, qw, &self.normed, h)?;
            residual(x, normed, rows * h)?;
            norm(
                &self.x,
                &layer.post_norm,
                &self.normed,
                (rows, h, HIDDEN_NORM_THREADS),
            )?;
            linear(layer.gate_up, &self.normed, h, &self.gate_up, 2 * self.ffn)?;
            let (gate_up, gated) = (pointer(&self.gate_up, s), pointer(&self.gated, s));
            let cfg = ops::silu_mul_grid(rows, self.ffn, gate_up, gated)?;
            kernels.prepare_fp16_store(s, &kernels.act_module)?;
            unsafe {
                s.launch_builder(&kernels.swiglu)
                    .arg(&gate_up)
                    .arg(&gated)
                    .arg(&rows_i)
                    .arg(&i32::try_from(self.ffn)?)
                    .arg(&0i32)
                    .launch(cfg)?;
            }
            kernels.finish_fp16_store(s, &kernels.act_module, "ffn")?;
            linear(layer.down, &self.gated, self.ffn, &self.normed, h)?;
            #[cfg(test)]
            if index == 43 && rows > 20 && h > 731 {
                let coordinate = s.clone_dtoh(&self.normed.slice(20 * h + 731..20 * h + 732))?[0];
                println!(
                    "H3_CONDITIONER_MLP layer=43 row=20 column=731 value={coordinate} finite={} utc={}",
                    coordinate.is_finite(),
                    pipeline::composition_stamp()?
                );
            }
            residual(x, normed, rows * h)?;
            if let Some(features) = input.deepstack.get(index) {
                let mut feature = 0usize;
                for &(first, n) in input.runs {
                    residual(
                        x + (2 * first * h) as u64,
                        pointer(features, s) + (2 * feature * h) as u64,
                        n * h,
                    )?;
                    feature += n;
                }
            }
            if let Some(tier) = self.tier.as_mut() {
                tier.ready()?.end(index, s)?;
            }
            if taps.contains(&(index + 1)) {
                tapped.push((index + 1, s.clone_dtoh(&self.x.slice(..rows * h))?));
            }
        }
        Ok(taps
            .iter()
            .map(|tap| {
                tapped
                    .iter()
                    .find(|(t, _)| t == tap)
                    .map(|(_, v)| v.clone())
                    .unwrap_or_default()
            })
            .collect())
    }
}

/// `[ids.len(), hidden]` BF16 rows of the published embedding table `embed`, read row by row.
pub(crate) fn embedding_rows(
    base: &mut Source<'_>,
    embed: &str,
    hidden: usize,
    ids: &[u32],
    fp16: bool,
) -> Result<Vec<bf16>> {
    let entry = base
        .manifest
        .entries
        .get(embed)
        .with_context(|| format!("manifest lacks {embed}"))?;
    ensure!(
        entry.dtype == Dtype::BF16 && entry.shape.len() == 2 && entry.shape[1] == hidden,
        "{embed}: {:?} {:?}",
        entry.dtype,
        entry.shape
    );
    let row = 2 * hidden;
    let mut out = Vec::with_capacity(ids.len() * hidden);
    let mut flushed = 0u64;
    for &id in ids {
        ensure!((id as usize) < entry.shape[0], "token {id} outside {embed}");
        let bytes = base
            .reader
            .read_range(embed, entry, id as usize * row, row)?;
        ensure!(
            <bf16 as Element>::finite(bytes),
            "{embed}: nonfinite row {id}"
        );
        let mut row_bytes = bytes.to_vec();
        if fp16 {
            flushed += crate::tensors::bf16_weight_to_fp16(embed, &mut row_bytes, false)?;
        }
        out.extend(
            row_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16::from_le_bytes(*b)),
        );
    }
    if flushed > 0 {
        eprintln!("{embed}: BF16 to FP16 flushed {flushed} values to +0");
    }
    Ok(out)
}

/// Fills `out` with `count` standard normals from one documented `(seed, stream)` Philox counter range.
/// `block` selects the launch geometry; the counter-based output is identical for every geometry.
pub(crate) fn draw_normals(
    s: &Arc<CudaStream>,
    normal: &CudaFunction,
    (seed, stream): (u64, u64),
    count: usize,
    block: u32,
) -> Result<CudaSlice<f32>> {
    // The kernel writes every one of the `count` outputs.
    let out = unsafe { s.alloc::<f32>(count) }?;
    let threads = count.div_ceil(4);
    unsafe {
        s.launch_builder(normal)
            .arg(&seed)
            .arg(&stream)
            .arg(&out)
            .arg(&(count as i64))
            .launch(ops::grid(threads.div_ceil(block as usize), block))?;
    }
    Ok(out)
}

/// Runs one MiniMax-H3 i2va request on GPU `device` with the transformer LoRA at `lora` (cuBLAS calibration under
/// `runtime`) and returns its u8 frames and stereo PCM. The four noise draws are generated natively on device from
/// `request.seed`; there is no recorded-draw path. `gguf` replaces the transformer safetensors with one
/// community GGUF file.
pub fn generate(
    model: &Path,
    lora: &Path,
    request: &crate::minimax_h3::H3Request,
    (device, runtime): (usize, &Path),
    gguf: Option<&Path>,
) -> Result<crate::minimax_h3::H3Output> {
    Ok(pipeline::run(model, lora, request, (device, runtime), gguf)?.output)
}

pub(crate) fn generate_hyperflow(
    model: &Path,
    transformer: &Path,
    request: &crate::minimax_h3::H3Request,
    device: (usize, &Path),
) -> Result<crate::minimax_h3::H3Output> {
    Ok(pipeline::run_hyperflow((model, transformer), request, device)?.output)
}

/// Six published image evaluations. `rows` is `[image rows, 96]`, references first. The returned buffer is those
/// image rows after the six Euler updates. Reference rows stay at their input values. Placement is derived.
pub fn image_sample(
    model: &Path,
    layout: &ImageLayout,
    (device, runtime): (usize, &Path),
    rows: &[f32],
    text: &[bf16],
) -> Result<Vec<f32>> {
    image_sample_trace(model, layout, (device, runtime), rows, text, None, None)
}

/// Same evaluations as [`image_sample`]. `trace` receives the generated rows after each Euler update.
/// `entering`, when present, replaces the image rows before evaluation k.
pub(crate) fn image_sample_trace(
    model: &Path,
    layout: &ImageLayout,
    (device, runtime): (usize, &Path),
    rows: &[f32],
    text: &[bf16],
    trace: Option<&mut Vec<Vec<f32>>>,
    entering: Option<&[Vec<f32>]>,
) -> Result<Vec<f32>> {
    let image = ImageSpec::read(model)?;
    let spec = image_block_spec(&image);
    let schedule = ImageSchedule::published()?;
    let width = image.row_width();
    ensure!(
        rows.len() == layout.image_indices.len() * width
            && text.len() == layout.text_indices.len() * spec.text_dim
            && !rows.is_empty()
            && rows.iter().all(|v| v.is_finite())
            && text.iter().all(|v| v.to_f32().is_finite()),
        "image sample extents"
    );
    let dir = model.join("transformer_diffusers");
    let manifest = MappedCheckpoint::open_component(&dir, "diffusion_pytorch_model")?
        .minimax_h3_image_manifest(&image)?;
    let plan = image_row_plan(layout, &schedule)?;
    let adaln = AdalnPlan::from_tags(&layout.token_tags, &plan)?;
    let device = Device::new(device)?;
    let ops = ops::Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let mut blas = open_blas(
        &device,
        &ops,
        runtime,
        Rc::new(Closure::new(true, "MiniMax-H3-Image".into())),
    )?;
    let table = AdalnTable::build(&device, &mut blas, &dir, &manifest, &spec, &adaln)?;
    let mut dit = ImageDit::new(
        &device,
        &mut blas,
        (&spec, &image),
        layout,
        &dir,
        &manifest,
        (
            Placement::Derived,
            crate::prefill::placement_visits(plan.len(), 1)?,
        ),
    )?;
    let kernels = BlockKernels::new(&device)?;
    let s = &device.stream;
    let context = BlockContext {
        s,
        blas: &blas,
        kernels: &kernels,
        spec: &spec,
        lora_scale: 1.0,
    };
    dit.sample_host(
        &context,
        (&table, &adaln),
        &schedule,
        (rows, text),
        (trace, entering),
    )
}

/// One Qwen3-VL conditioner prompt: prompt tokens with their image grids and packed `pixel_values`.
pub(crate) struct ConditionerPrompt {
    pub tokens: Vec<u32>,
    pub modality: Vec<u8>,
    pub grids: Vec<crate::vision_input::ImageGrid>,
    pub pixels: Vec<f32>,
}

/// Image-token runs of a prompt as `(first row, rows)`.
pub(crate) fn image_runs(tokens: &[u32], image_token: u32) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (row, &id) in tokens.iter().enumerate() {
        if id != image_token {
            continue;
        }
        match runs.last_mut() {
            Some((first, n)) if *first + *n == row => *n += 1,
            _ => runs.push((row, 1)),
        }
    }
    runs
}

/// BF16 mRoPE table `[rows, head_dim]` of a conditioner cell from its validated position plan.
pub(crate) fn conditioner_rope(
    spec: &crate::model_spec::ModelSpec,
    cell: &ConditionerPrompt,
) -> Result<Vec<bf16>> {
    let vision = spec.vision.as_ref().context("vision missing")?;
    let section = vision.mrope_section.context("mRoPE section missing")?;
    let plan = crate::vision_input::MultimodalInput {
        input_ids: &cell.tokens,
        modality_ids: &cell.modality,
        pixel_values: &cell.pixels,
        grids: &cell.grids,
        audio: &[],
    }
    .validate(spec, cell.tokens.len())?;
    Ok(
        crate::minimax_h3::mrope_table(&plan, section, spec.rope_theta, spec.head_dim)?
            .into_iter()
            .map(bf16::from_f32)
            .collect(),
    )
}

/// Conditioner input of one cell: table rows for text tokens, `merged` for the image rows in order.
pub(crate) fn conditioner_embeds(
    cell: &ConditionerPrompt,
    image_token: u32,
    table: &BTreeMap<u32, Vec<bf16>>,
    merged: &[bf16],
    hidden: usize,
) -> Result<Vec<bf16>> {
    let mut embeds = Vec::with_capacity(cell.tokens.len() * hidden);
    let mut feature = 0usize;
    for &id in &cell.tokens {
        if id == image_token {
            embeds.extend_from_slice(
                merged
                    .get(feature * hidden..(feature + 1) * hidden)
                    .context("fewer image features than image tokens")?,
            );
            feature += 1;
        } else {
            embeds.extend_from_slice(table.get(&id).context("embedding row missing")?);
        }
    }
    ensure!(
        feature * hidden == merged.len(),
        "more image features than image tokens"
    );
    Ok(embeds)
}

#[cfg(test)]
#[path = "engine_minimax_h3_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "engine_minimax_h3_direct_batch_tests.rs"]
mod h3_direct_batch_tests;

#[cfg(test)]
#[path = "engine_minimax_h3_sm75_swiglu_scale.rs"]
mod sm75_swiglu_scale;
