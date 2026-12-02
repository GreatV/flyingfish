//! TPU execution backend built directly on the PJRT C API and StableHLO.

pub mod audio_vae;
pub mod dit_block;
pub mod hlo;
pub mod minimax_h3;
pub mod pjrt;
pub mod plan;
pub mod vae_encoder;
pub mod video_dit;
pub mod video_session;
pub mod video_vae;
pub mod vision;
pub mod vision_vae_hlo;

#[cfg(test)]
#[path = "audio_video_vae_gate_tests.rs"]
mod audio_video_vae_gate_tests;
#[cfg(test)]
#[path = "gate_tests.rs"]
mod gate_tests;
#[cfg(test)]
#[path = "video_gate_tests.rs"]
mod video_gate_tests;

use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use pjrt::{
    AttrValue, BufferType, CompiledMemoryStats, HostBufferSpec, HostSemantics, MemoryKindInfo,
    MemoryStats, PjrtApi,
};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::c_void,
    fmt::Write as _,
    fs,
    io::ErrorKind,
    path::Path,
    ptr,
    rc::Rc,
    slice,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

static CACHE_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, Serialize)]
pub struct DeviceAttributes {
    pub pjrt_major: i32,
    pub pjrt_minor: i32,
    pub pjrt_api_struct_size: usize,
    pub platform_name: String,
    pub platform_version: String,
    pub plugin_attributes: BTreeMap<String, AttrValue>,
    pub total_devices: usize,
    pub addressable_devices: usize,
    pub device_id: i32,
    pub local_hardware_id: i32,
    pub chip_kind: String,
    pub debug_string: String,
    pub device_attributes: BTreeMap<String, AttrValue>,
    pub default_memory_kind: String,
    pub addressable_memories: Vec<MemoryKindInfo>,
    pub memory_stats: MemoryStats,
}

struct ClientInner {
    api: Arc<PjrtApi>,
    client: *mut c_void,
}

impl Drop for ClientInner {
    fn drop(&mut self) {
        self.api.destroy_client(self.client);
    }
}

pub struct TpuDevice {
    inner: Rc<ClientInner>,
    device: *mut c_void,
    default_memory: *mut c_void,
    valid_memories: Vec<*mut c_void>,
    pub attributes: DeviceAttributes,
}

impl TpuDevice {
    /// Opens `FF_TPU_LIB` when set, otherwise loads `libtpu.so` from the dynamic linker search path.
    pub fn open_default(device_index: usize) -> Result<Self> {
        let lib_path = std::env::var_os("FF_TPU_LIB")
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from("libtpu.so"));
        Self::open(&lib_path, device_index)
    }

    pub fn open(library_path: &Path, device_index: usize) -> Result<Self> {
        let api = PjrtApi::load(library_path)?;
        let plugin_attributes = api.plugin_attributes()?;
        let client = api.create_client()?;
        let inner = Rc::new(ClientInner {
            api: Arc::clone(&api),
            client,
        });
        let platform_name = api.client_platform_name(client)?;
        let platform_version = api.client_platform_version(client)?;
        let all_devices = api.client_devices(client, false)?;
        let addressable = api.client_devices(client, true)?;
        ensure!(
            device_index < addressable.len(),
            "TPU device index {device_index} out of range (addressable={})",
            addressable.len()
        );
        let device = addressable[device_index];
        ensure!(
            !device.is_null(),
            "TPU addressable device {device_index} handle is null"
        );
        let desc = api.device_description(device)?;
        let device_id = api.description_id(desc)?;
        let local_hardware_id = api.device_local_hardware_id(device)?;
        let chip_kind = api.description_kind(desc)?;
        let debug_string = api.description_debug_string(desc)?;
        let device_attributes = api.description_attributes(desc)?;
        let default_memory = api.device_default_memory(device)?;
        let default_memory_kind = api.memory_kind(default_memory)?;
        let addressable_memories = api.device_addressable_memories(device)?;
        let valid_memories = collect_valid_memories(default_memory, &addressable_memories)?;
        let memory_stats = api.device_memory_stats(device)?;

        let attributes = DeviceAttributes {
            pjrt_major: api.major_version,
            pjrt_minor: api.minor_version,
            pjrt_api_struct_size: api.struct_size,
            platform_name,
            platform_version,
            plugin_attributes,
            total_devices: all_devices.len(),
            addressable_devices: addressable.len(),
            device_id,
            local_hardware_id,
            chip_kind,
            debug_string,
            device_attributes,
            default_memory_kind,
            addressable_memories,
            memory_stats,
        };
        Ok(Self {
            inner,
            device,
            default_memory,
            valid_memories,
            attributes,
        })
    }

    pub fn architecture(&self) -> crate::backend::setup::DeviceArchitecture {
        crate::backend::setup::DeviceArchitecture::Tpu(self.attributes.chip_kind.clone())
    }

    pub fn memory_stats(&self) -> Result<MemoryStats> {
        self.inner.api.device_memory_stats(self.device)
    }

    fn wrap_loaded_executable(
        &self,
        handle: *mut c_void,
        aliased_inputs: Vec<i64>,
    ) -> Result<TpuExecutable> {
        let (num_outputs, compiled_memory_stats) =
            match self.inner.api.loaded_executable_metadata(handle) {
                Ok(meta) => meta,
                Err(err) => {
                    self.inner.api.destroy_loaded_executable(handle);
                    return Err(err);
                }
            };
        Ok(TpuExecutable {
            inner: Rc::clone(&self.inner),
            device: self.device,
            handle,
            num_outputs,
            compiled_memory_stats,
            aliased_inputs,
        })
    }

    pub fn compile_mlir(&self, mlir: &str) -> Result<TpuExecutable> {
        ensure_no_preexisting_aliasing(mlir)?;
        let handle =
            self.inner
                .api
                .compile_mlir(self.inner.client, self.attributes.device_id, mlir)?;
        self.wrap_loaded_executable(handle, Vec::new())
    }

    /// Compiles `mlir` with `{tf.aliasing_output = out_idx : i32}` on every `(in_idx, out_idx)`
    /// pair in `donated_pairs`. Borrowed `execute*` calls protect aliased inputs automatically;
    /// owned `execute*_donating` calls donate them in place.
    pub fn compile_mlir_donating(
        &self,
        mlir: &str,
        donated_pairs: &[(usize, usize)],
    ) -> Result<TpuExecutable> {
        let annotated = annotate_mlir_input_aliasing(mlir, donated_pairs)?;
        let aliased_inputs = sorted_aliased_inputs(donated_pairs)?;
        let handle = self.inner.api.compile_mlir(
            self.inner.client,
            self.attributes.device_id,
            &annotated,
        )?;
        self.wrap_loaded_executable(handle, aliased_inputs)
    }

    /// Loads a serialized PJRT executable produced by [`TpuExecutable::serialize`] for this device.
    pub fn deserialize_and_load(
        &self,
        serialized: &[u8],
        mut aliased_inputs: Vec<i64>,
    ) -> Result<TpuExecutable> {
        for &idx in &aliased_inputs {
            ensure!(idx >= 0, "negative aliased input index {idx}");
        }
        aliased_inputs.sort_unstable();
        aliased_inputs.dedup();
        let handle = self
            .inner
            .api
            .deserialize_and_load_executable(self.inner.client, serialized)?;
        self.wrap_loaded_executable(handle, aliased_inputs)
    }

    /// Loads a cached compiled executable from `cache_dir` keyed by
    /// `(platform_name, platform_version, chip_kind, device_id, mlir)`, compiling and writing on miss.
    pub fn compile_mlir_cached(&self, mlir: &str, cache_dir: &Path) -> Result<TpuExecutable> {
        self.compile_mlir_donating_cached(mlir, &[], cache_dir)
    }

    /// Cached counterpart to [`Self::compile_mlir_donating`].
    pub fn compile_mlir_donating_cached(
        &self,
        mlir: &str,
        donated_pairs: &[(usize, usize)],
        cache_dir: &Path,
    ) -> Result<TpuExecutable> {
        let annotated = annotate_mlir_input_aliasing(mlir, donated_pairs)?;
        let aliased_inputs = sorted_aliased_inputs(donated_pairs)?;
        let key = executable_cache_key(&self.attributes, &annotated);
        let cache_path = cache_dir.join(format!("{key}.pjrt"));
        match fs::read(&cache_path) {
            Ok(bytes) => {
                ensure!(
                    !bytes.is_empty(),
                    "PJRT executable cache entry {} is empty",
                    cache_path.display()
                );
                self.deserialize_and_load(&bytes, aliased_inputs)
                    .with_context(|| {
                        format!(
                            "deserialize cached PJRT executable {}",
                            cache_path.display()
                        )
                    })
            }
            Err(err) if err.kind() == ErrorKind::NotFound => {
                let handle = self.inner.api.compile_mlir(
                    self.inner.client,
                    self.attributes.device_id,
                    &annotated,
                )?;
                let exec = self.wrap_loaded_executable(handle, aliased_inputs)?;
                let payload = exec.serialize()?;
                write_cache_file_atomic(cache_dir, &cache_path, &key, &payload)?;
                Ok(exec)
            }
            Err(err) => Err(err).with_context(|| {
                format!("read PJRT executable cache entry {}", cache_path.display())
            }),
        }
    }

    pub fn pinned_host_memory(&self) -> Option<&MemoryKindInfo> {
        self.attributes
            .addressable_memories
            .iter()
            .find(|m| m.kind == "pinned_host")
    }

    pub fn upload_bf16(
        &self,
        data: &[bf16],
        dims: &[i64],
        semantics: HostSemantics,
    ) -> Result<TpuBuffer> {
        self.upload_bf16_to_memory(data, dims, semantics, None)
    }

    pub fn upload_bf16_to_memory(
        &self,
        data: &[bf16],
        dims: &[i64],
        semantics: HostSemantics,
        target_memory: Option<&MemoryKindInfo>,
    ) -> Result<TpuBuffer> {
        let elems = checked_elements(dims)?;
        ensure!(
            data.len() == elems,
            "upload_bf16 length {} != dims product {elems}",
            data.len()
        );
        let (device, memory) = self.resolve_target_memory(target_memory)?;
        let handle = unsafe {
            self.inner.api.buffer_from_host_buffer(
                self.inner.client,
                HostBufferSpec {
                    data: data.as_ptr() as *const c_void,
                    buffer_type: BufferType::Bf16,
                    dims,
                    semantics,
                    device,
                    memory,
                },
            )?
        };
        Ok(TpuBuffer {
            inner: Rc::clone(&self.inner),
            handle,
            byte_len: elems * BufferType::Bf16.byte_width(),
        })
    }

    /// Starts an asynchronous BF16 upload from raw little-endian bytes (`2 * product(dims)` bytes).
    ///
    /// # Safety
    ///
    /// For `HostSemantics::ImmutableUntilTransferCompletes`, `bytes` must remain live
    /// and unmodified until the returned [`TpuEvent`] completes or drops.
    pub unsafe fn upload_bf16_bytes_async(
        &self,
        bytes: &[u8],
        dims: &[i64],
        semantics: HostSemantics,
        target_memory: Option<&MemoryKindInfo>,
    ) -> Result<(TpuBuffer, TpuEvent)> {
        let elems = checked_elements(dims)?;
        let expected_bytes = elems
            .checked_mul(BufferType::Bf16.byte_width())
            .context("upload_bf16_bytes_async byte len overflow")?;
        ensure!(
            bytes.len() == expected_bytes,
            "upload_bf16_bytes_async byte len {} != expected {expected_bytes}",
            bytes.len()
        );
        let (device, memory) = self.resolve_target_memory(target_memory)?;
        let (handle, done_event) = unsafe {
            self.inner.api.buffer_from_host_buffer_async(
                self.inner.client,
                HostBufferSpec {
                    data: bytes.as_ptr().cast::<c_void>(),
                    buffer_type: BufferType::Bf16,
                    dims,
                    semantics,
                    device,
                    memory,
                },
            )?
        };
        Ok((
            TpuBuffer {
                inner: Rc::clone(&self.inner),
                handle,
                byte_len: expected_bytes,
            },
            TpuEvent {
                inner: Rc::clone(&self.inner),
                handle: done_event,
                context: "BufferFromHostBuffer.done_with_host_buffer",
            },
        ))
    }

    pub fn upload_i32(
        &self,
        data: &[i32],
        dims: &[i64],
        semantics: HostSemantics,
    ) -> Result<TpuBuffer> {
        let elems = checked_elements(dims)?;
        ensure!(
            data.len() == elems,
            "upload_i32 length {} != dims product {elems}",
            data.len()
        );
        let handle = unsafe {
            self.inner.api.buffer_from_host_buffer(
                self.inner.client,
                HostBufferSpec {
                    data: data.as_ptr() as *const c_void,
                    buffer_type: BufferType::S32,
                    dims,
                    semantics,
                    device: self.device,
                    memory: ptr::null_mut(),
                },
            )?
        };
        Ok(TpuBuffer {
            inner: Rc::clone(&self.inner),
            handle,
            byte_len: elems * BufferType::S32.byte_width(),
        })
    }

    pub fn upload_u8(
        &self,
        data: &[u8],
        semantics: HostSemantics,
        target_memory: Option<&MemoryKindInfo>,
    ) -> Result<TpuBuffer> {
        let dims = [i64::try_from(data.len()).context("u8 buffer length overflows i64")?];
        let (device, memory) = self.resolve_target_memory(target_memory)?;
        let handle = unsafe {
            self.inner.api.buffer_from_host_buffer(
                self.inner.client,
                HostBufferSpec {
                    data: data.as_ptr() as *const c_void,
                    buffer_type: BufferType::U8,
                    dims: &dims,
                    semantics,
                    device,
                    memory,
                },
            )?
        };
        Ok(TpuBuffer {
            inner: Rc::clone(&self.inner),
            handle,
            byte_len: data.len(),
        })
    }

    pub fn upload_pred(
        &self,
        data: &[u8],
        dims: &[i64],
        semantics: HostSemantics,
        target_memory: Option<&MemoryKindInfo>,
    ) -> Result<TpuBuffer> {
        let elems = checked_elements(dims)?;
        validate_pred_bytes(data, elems)?;
        let (device, memory) = self.resolve_target_memory(target_memory)?;
        let handle = unsafe {
            self.inner.api.buffer_from_host_buffer(
                self.inner.client,
                HostBufferSpec {
                    data: data.as_ptr() as *const c_void,
                    buffer_type: BufferType::Pred,
                    dims,
                    semantics,
                    device,
                    memory,
                },
            )?
        };
        Ok(TpuBuffer {
            inner: Rc::clone(&self.inner),
            handle,
            byte_len: elems * BufferType::Pred.byte_width(),
        })
    }

    pub fn upload_f32(
        &self,
        data: &[f32],
        dims: &[i64],
        semantics: HostSemantics,
    ) -> Result<TpuBuffer> {
        self.upload_f32_to_memory(data, dims, semantics, None)
    }

    pub fn upload_f32_to_memory(
        &self,
        data: &[f32],
        dims: &[i64],
        semantics: HostSemantics,
        target_memory: Option<&MemoryKindInfo>,
    ) -> Result<TpuBuffer> {
        let elems = checked_elements(dims)?;
        ensure!(
            data.len() == elems,
            "upload_f32 length {} != dims product {elems}",
            data.len()
        );
        let (device, memory) = self.resolve_target_memory(target_memory)?;
        let handle = unsafe {
            self.inner.api.buffer_from_host_buffer(
                self.inner.client,
                HostBufferSpec {
                    data: data.as_ptr() as *const c_void,
                    buffer_type: BufferType::F32,
                    dims,
                    semantics,
                    device,
                    memory,
                },
            )?
        };
        Ok(TpuBuffer {
            inner: Rc::clone(&self.inner),
            handle,
            byte_len: elems * BufferType::F32.byte_width(),
        })
    }

    fn resolve_target_memory(
        &self,
        target_memory: Option<&MemoryKindInfo>,
    ) -> Result<(*mut c_void, *mut c_void)> {
        resolve_target_memory_handle(self.device, &self.valid_memories, target_memory)
    }

    pub fn copy_buffer_to_default_hbm(&self, src: &TpuBuffer) -> Result<TpuBuffer> {
        ensure_same_client(&self.inner, &src.inner, "copy_buffer_to_default_hbm")?;
        let handle = self
            .inner
            .api
            .buffer_copy_to_memory(src.handle, self.default_memory)?;
        Ok(TpuBuffer {
            inner: Rc::clone(&self.inner),
            handle,
            byte_len: src.byte_len,
        })
    }

    pub fn copy_buffer_to_default_hbm_async(&self, src: &TpuBuffer) -> Result<TpuBuffer> {
        ensure_same_client(&self.inner, &src.inner, "copy_buffer_to_default_hbm_async")?;
        let handle = self
            .inner
            .api
            .buffer_copy_to_memory_async(src.handle, self.default_memory)?;
        Ok(TpuBuffer {
            inner: Rc::clone(&self.inner),
            handle,
            byte_len: src.byte_len,
        })
    }

    pub fn alloc_dma_mapped(&self, len: usize) -> Result<DmaMappedHostBuffer> {
        let region = alloc_host_dma_region(len)?;
        // SAFETY: `region.ptr..region.ptr+region.mapped_len` is an exclusive, page-aligned, prefaulted mapping.
        if let Err(err) = unsafe {
            self.inner
                .api
                .dma_map(self.inner.client, region.ptr, region.mapped_len)
        } {
            // SAFETY: `dma_map` failed; no device DMA references `region.ptr`.
            unsafe { unmap_host_dma_region(region.ptr, region.mapped_len, region.mlocked) };
            return Err(err);
        }
        Ok(DmaMappedHostBuffer {
            inner: Rc::clone(&self.inner),
            ptr: region.ptr,
            len,
            mapped_len: region.mapped_len,
            mlocked: region.mlocked,
            mlock_errno: region.mlock_errno,
        })
    }
}

pub struct DmaMappedHostBuffer {
    inner: Rc<ClientInner>,
    ptr: *mut c_void,
    len: usize,
    mapped_len: usize,
    pub mlocked: bool,
    pub mlock_errno: i32,
}

impl DmaMappedHostBuffer {
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` owns `self.mapped_len >= self.len` initialized bytes with `self.len <= isize::MAX`.
        unsafe { slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` exclusively owns `self.mapped_len >= self.len` initialized bytes with `self.len <= isize::MAX`.
        unsafe { slice::from_raw_parts_mut(self.ptr as *mut u8, self.len) }
    }
}

impl Drop for DmaMappedHostBuffer {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was DMA-mapped on `self.inner.client` in `alloc_dma_mapped`.
        let unmapped = unsafe { self.inner.api.dma_unmap(self.inner.client, self.ptr) }.is_ok();
        // SAFETY: releases the mapping only when `dma_unmap` succeeded; retains it on failure.
        let _ = unsafe {
            release_host_dma_region_if_unmapped(self.ptr, self.mapped_len, self.mlocked, unmapped)
        };
    }
}

fn collect_valid_memories(
    default_memory: *mut c_void,
    addressable_memories: &[MemoryKindInfo],
) -> Result<Vec<*mut c_void>> {
    ensure!(
        !default_memory.is_null(),
        "TPU default memory handle is null"
    );
    let mut valid = Vec::with_capacity(addressable_memories.len() + 1);
    valid.push(default_memory);
    for info in addressable_memories {
        ensure!(
            !info.handle.is_null(),
            "TPU addressable memory '{}' handle is null",
            info.kind
        );
        if !valid.contains(&info.handle) {
            valid.push(info.handle);
        }
    }
    Ok(valid)
}

fn resolve_target_memory_handle(
    device: *mut c_void,
    valid_memories: &[*mut c_void],
    target_memory: Option<&MemoryKindInfo>,
) -> Result<(*mut c_void, *mut c_void)> {
    match target_memory {
        Some(info) => {
            ensure!(
                !info.handle.is_null(),
                "target TPU memory '{}' handle is null",
                info.kind
            );
            ensure!(
                valid_memories.contains(&info.handle),
                "target TPU memory '{}' ({:p}) does not belong to this TPU device",
                info.kind,
                info.handle
            );
            Ok((ptr::null_mut(), info.handle))
        }
        None => {
            ensure!(!device.is_null(), "TPU device handle is null");
            Ok((device, ptr::null_mut()))
        }
    }
}

fn ensure_same_client<T>(expected: &Rc<T>, actual: &Rc<T>, op: &str) -> Result<()> {
    ensure!(
        Rc::ptr_eq(expected, actual),
        "{op}: TPU buffer belongs to a different PJRT client"
    );
    Ok(())
}

struct HostDmaRegion {
    ptr: *mut c_void,
    mapped_len: usize,
    mlocked: bool,
    mlock_errno: i32,
}

fn os_page_size() -> Result<usize> {
    // SAFETY: `_SC_PAGESIZE` is a valid `sysconf` query.
    let raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    usize::try_from(raw)
        .ok()
        .filter(|&p| p.is_power_of_two())
        .with_context(|| format!("sysconf(_SC_PAGESIZE) returned invalid page size {raw}"))
}

fn dma_mapped_size(len: usize, page_size: usize) -> Result<usize> {
    ensure!(len > 0, "DMA-mapped buffer length must be positive");
    ensure!(
        page_size.is_power_of_two(),
        "invalid OS page size {page_size}"
    );
    ensure!(
        len <= isize::MAX as usize,
        "DMA-mapped buffer length {len} exceeds isize::MAX"
    );
    len.checked_next_multiple_of(page_size)
        .filter(|&n| n <= isize::MAX as usize)
        .with_context(|| {
            format!(
                "DMA-mapped buffer length {len} overflows page-aligned limit (page_size={page_size})"
            )
        })
}

fn alloc_host_dma_region(len: usize) -> Result<HostDmaRegion> {
    let page_size = os_page_size()?;
    let mapped_len = dma_mapped_size(len, page_size)?;
    // SAFETY: anonymous private `mmap` of `mapped_len > 0` page-aligned bytes.
    let raw = unsafe {
        libc::mmap(
            ptr::null_mut(),
            mapped_len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if raw == libc::MAP_FAILED || raw.is_null() {
        let err = std::io::Error::last_os_error();
        bail!("mmap({mapped_len}) failed: {err}");
    }
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `raw` is a live page-aligned `mmap` region of `mapped_len` bytes.
        let rc = unsafe { libc::madvise(raw, mapped_len, libc::MADV_DONTFORK) };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            // SAFETY: `raw` is a live `mapped_len`-byte `mmap` region not yet DMA-mapped.
            let _ = unsafe { libc::munmap(raw, mapped_len) };
            bail!("madvise(MADV_DONTFORK, {mapped_len}) failed: {err}");
        }
    }
    // Prefault 1 byte per OS page; `MAP_ANONYMOUS` pages are kernel zero-filled.
    let base = raw.cast::<u8>();
    for offset in (0..mapped_len).step_by(page_size) {
        // SAFETY: `offset < mapped_len <= isize::MAX` inside the writable `mmap` region.
        unsafe { ptr::write_volatile(base.add(offset), 0u8) };
    }
    // `mlock` is non-fatal when `RLIMIT_MEMLOCK` denies it; lock status is surfaced to callers.
    // SAFETY: `raw..raw+mapped_len` is a live page-aligned `mmap` region.
    let mlock_rc = unsafe { libc::mlock(raw, mapped_len) };
    let mlocked = mlock_rc == 0;
    let mlock_errno = if mlocked {
        0
    } else {
        std::io::Error::last_os_error().raw_os_error().unwrap_or(-1)
    };
    Ok(HostDmaRegion {
        ptr: raw,
        mapped_len,
        mlocked,
        mlock_errno,
    })
}

unsafe fn unmap_host_dma_region(ptr: *mut c_void, mapped_len: usize, mlocked: bool) {
    if mlocked {
        // SAFETY: caller guarantees `ptr..ptr+mapped_len` is a locked `mmap` region.
        let _ = unsafe { libc::munlock(ptr, mapped_len) };
    }
    // SAFETY: caller guarantees `ptr..ptr+mapped_len` is a live `mmap` region.
    let _ = unsafe { libc::munmap(ptr, mapped_len) };
}

unsafe fn release_host_dma_region_if_unmapped(
    ptr: *mut c_void,
    mapped_len: usize,
    mlocked: bool,
    dma_unmap_ok: bool,
) -> bool {
    if dma_unmap_ok {
        // SAFETY: caller guarantees `ptr..ptr+mapped_len` is a live `mmap` region and `dma_unmap` succeeded.
        unsafe { unmap_host_dma_region(ptr, mapped_len, mlocked) };
        true
    } else {
        false
    }
}

pub struct TpuBuffer {
    inner: Rc<ClientInner>,
    handle: *mut c_void,
    byte_len: usize,
}

impl TpuBuffer {
    pub fn on_device_size_in_bytes(&self) -> Result<usize> {
        self.inner.api.buffer_on_device_size(self.handle)
    }

    pub fn download_bytes(&self) -> Result<Vec<u8>> {
        let mut out = vec![0u8; self.byte_len];
        self.inner.api.buffer_to_host(self.handle, &mut out)?;
        Ok(out)
    }

    pub fn await_ready(&self) -> Result<()> {
        self.inner.api.await_buffer_ready(self.handle)
    }

    pub fn download_bf16(&self) -> Result<Vec<bf16>> {
        ensure!(
            self.byte_len.is_multiple_of(2),
            "BF16 buffer byte length {} is odd",
            self.byte_len
        );
        #[cfg(target_endian = "little")]
        {
            const _: () = assert!(std::mem::size_of::<bf16>() == 2);
            let mut out = vec![bf16::ZERO; self.byte_len / 2];
            // SAFETY: `bf16` is 2-byte little-endian POD; `raw` spans `out`'s initialized storage.
            let raw =
                unsafe { slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), self.byte_len) };
            self.inner.api.buffer_to_host(self.handle, raw)?;
            Ok(out)
        }
        #[cfg(not(target_endian = "little"))]
        {
            let bytes = self.download_bytes()?;
            Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16::from_le_bytes(c))
                .collect())
        }
    }

    pub fn download_f32(&self) -> Result<Vec<f32>> {
        ensure!(
            self.byte_len.is_multiple_of(4),
            "F32 buffer byte length {} is not divisible by 4",
            self.byte_len
        );
        #[cfg(target_endian = "little")]
        {
            const _: () = assert!(std::mem::size_of::<f32>() == 4);
            let mut out = vec![0.0f32; self.byte_len / 4];
            // SAFETY: `f32` is 4-byte little-endian POD; `raw` spans `out`'s initialized storage.
            let raw =
                unsafe { slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), self.byte_len) };
            self.inner.api.buffer_to_host(self.handle, raw)?;
            Ok(out)
        }
        #[cfg(not(target_endian = "little"))]
        {
            let bytes = self.download_bytes()?;
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect())
        }
    }
}

impl Drop for TpuBuffer {
    fn drop(&mut self) {
        self.inner.api.destroy_buffer(self.handle);
    }
}

pub struct TpuEvent {
    inner: Rc<ClientInner>,
    handle: *mut c_void,
    context: &'static str,
}

impl TpuEvent {
    pub fn wait(mut self) -> Result<()> {
        let h = self.handle;
        self.handle = ptr::null_mut();
        self.inner.api.await_and_destroy_event(h, self.context)
    }
}

impl Drop for TpuEvent {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let h = self.handle;
            self.handle = ptr::null_mut();
            let _ = self.inner.api.await_and_destroy_event(h, self.context);
        }
    }
}

/// Input argument passed to [`TpuExecutable::execute_async_donating`].
pub enum ExecInput<'a> {
    /// Retained by the caller; marked non-donatable if the compiled executable aliases this slot.
    Borrowed(&'a TpuBuffer),
    /// Consumed by execution so XLA reuses its HBM storage for the aliased output buffer.
    Donated(TpuBuffer),
}

pub struct TpuExecutable {
    inner: Rc<ClientInner>,
    device: *mut c_void,
    handle: *mut c_void,
    pub num_outputs: usize,
    pub compiled_memory_stats: CompiledMemoryStats,
    aliased_inputs: Vec<i64>,
}

/// Validates PJRT `CompiledMemoryStats.peak_memory_in_bytes` against one block's weight argument bytes.
pub(crate) fn validated_compiled_peak_bytes(
    stats: &CompiledMemoryStats,
    min_weight_bytes: u64,
    context: &str,
) -> Result<u64> {
    ensure!(
        stats.peak_memory_in_bytes > 0,
        "{context}: PJRT CompiledMemoryStats reported non-positive peak_memory_in_bytes={}",
        stats.peak_memory_in_bytes
    );
    let peak = stats.peak_memory_in_bytes as u64;
    ensure!(
        peak > min_weight_bytes,
        "{context}: PJRT CompiledMemoryStats peak_memory_in_bytes={peak} does not exceed block weight bytes {min_weight_bytes}"
    );
    Ok(peak)
}

impl TpuExecutable {
    pub(crate) fn compiled_peak_bytes(&self, min_weight_bytes: u64, context: &str) -> Result<u64> {
        validated_compiled_peak_bytes(&self.compiled_memory_stats, min_weight_bytes, context)
    }

    pub fn aliased_inputs(&self) -> &[i64] {
        &self.aliased_inputs
    }

    pub fn serialize(&self) -> Result<Vec<u8>> {
        self.inner.api.serialize_loaded_executable(self.handle)
    }

    pub fn execute(
        &self,
        inputs: &[&TpuBuffer],
        output_byte_lens: &[usize],
    ) -> Result<Vec<TpuBuffer>> {
        let (outputs, event) = self.execute_async(inputs, output_byte_lens)?;
        event.wait()?;
        Ok(outputs)
    }

    pub fn execute_async(
        &self,
        inputs: &[&TpuBuffer],
        output_byte_lens: &[usize],
    ) -> Result<(Vec<TpuBuffer>, TpuEvent)> {
        for b in inputs {
            ensure_same_client(&self.inner, &b.inner, "execute_async")?;
        }
        let handles: Vec<*mut c_void> = inputs.iter().map(|b| b.handle).collect();
        self.execute_handles_async(&handles, &self.aliased_inputs, output_byte_lens)
    }

    pub fn execute_donating(
        &self,
        inputs: Vec<ExecInput<'_>>,
        output_byte_lens: &[usize],
    ) -> Result<Vec<TpuBuffer>> {
        let (outputs, event) = self.execute_async_donating(inputs, output_byte_lens)?;
        event.wait()?;
        Ok(outputs)
    }

    pub fn execute_async_donating(
        &self,
        inputs: Vec<ExecInput<'_>>,
        output_byte_lens: &[usize],
    ) -> Result<(Vec<TpuBuffer>, TpuEvent)> {
        let mut handles = Vec::with_capacity(inputs.len());
        let mut donated_mask = Vec::with_capacity(inputs.len());
        for input in &inputs {
            match input {
                ExecInput::Borrowed(b) => {
                    ensure_same_client(&self.inner, &b.inner, "execute_async_donating")?;
                    handles.push(b.handle);
                    donated_mask.push(false);
                }
                ExecInput::Donated(b) => {
                    ensure_same_client(&self.inner, &b.inner, "execute_async_donating")?;
                    handles.push(b.handle);
                    donated_mask.push(true);
                }
            }
        }
        let non_donatable = resolve_non_donatable_indices(&self.aliased_inputs, &donated_mask)?;
        let result = self.execute_handles_async(&handles, &non_donatable, output_byte_lens);
        drop(inputs);
        result
    }

    fn execute_handles_async(
        &self,
        handles: &[*mut c_void],
        non_donatable_input_indices: &[i64],
        output_byte_lens: &[usize],
    ) -> Result<(Vec<TpuBuffer>, TpuEvent)> {
        ensure!(
            output_byte_lens.len() == self.num_outputs,
            "executable produces {} outputs, caller supplied {} byte lengths",
            self.num_outputs,
            output_byte_lens.len()
        );
        let (raw_outs, event_handle) = self.inner.api.execute_single_device_async(
            self.handle,
            self.device,
            handles,
            non_donatable_input_indices,
            self.num_outputs,
        )?;
        let outputs = raw_outs
            .into_iter()
            .zip(output_byte_lens.iter().copied())
            .map(|(handle, byte_len)| TpuBuffer {
                inner: Rc::clone(&self.inner),
                handle,
                byte_len,
            })
            .collect();
        Ok((
            outputs,
            TpuEvent {
                inner: Rc::clone(&self.inner),
                handle: event_handle,
                context: "PJRT_LoadedExecutable_Execute",
            },
        ))
    }
}

impl Drop for TpuExecutable {
    fn drop(&mut self) {
        self.inner.api.destroy_loaded_executable(self.handle);
    }
}

fn validate_pred_bytes(data: &[u8], elems: usize) -> Result<()> {
    ensure!(
        data.len() == elems,
        "upload_pred length {} != dims product {elems}",
        data.len()
    );
    if let Some((idx, &val)) = data.iter().enumerate().find(|&(_, &b)| b > 1) {
        anyhow::bail!("upload_pred element {idx} has value {val}; expected 0 or 1");
    }
    Ok(())
}

fn ensure_no_preexisting_aliasing(mlir: &str) -> Result<()> {
    for attr in [
        "tf.aliasing_output",
        "mhlo.aliasing_output",
        "jax.buffer_donor",
    ] {
        ensure!(
            !mlir.contains(attr),
            "MLIR module carries pre-existing aliasing attribute `{attr}`; pass donated_pairs to compile_mlir_donating"
        );
    }
    Ok(())
}

/// Attaches `{tf.aliasing_output = out_idx : i32}` to every `(in_idx, out_idx)` argument of
/// `func.func public @main(...)`, verifying unique indices and identical input/output tensor types.
pub fn annotate_mlir_input_aliasing(
    mlir: &str,
    donated_pairs: &[(usize, usize)],
) -> Result<String> {
    ensure_no_preexisting_aliasing(mlir)?;
    if donated_pairs.is_empty() {
        return Ok(mlir.to_owned());
    }
    let mut in_to_out = BTreeMap::new();
    let mut seen_outputs = BTreeSet::new();
    for &(in_idx, out_idx) in donated_pairs {
        let _ = i32::try_from(out_idx).context("aliased output index overflows i32")?;
        ensure!(
            in_to_out.insert(in_idx, out_idx).is_none(),
            "duplicate donated input index {in_idx}"
        );
        ensure!(
            seen_outputs.insert(out_idx),
            "duplicate aliased output index {out_idx}"
        );
    }

    const HEADER: &str = "func.func public @main(";
    let header_pos = mlir
        .find(HEADER)
        .context("MLIR module missing `func.func public @main(`")?;
    let params_start = header_pos + HEADER.len();
    let params_end = find_matching_delim(mlir, params_start, '(', ')')
        .context("unterminated `@main(` parameter list in MLIR")?;
    let after_params = &mlir[params_end + 1..];
    let arrow_rel = after_params
        .find("->")
        .context("MLIR `@main` missing return type arrow `->`")?;
    let ret_start = params_end + 1 + arrow_rel + 2;
    let body_rel = mlir[ret_start..]
        .find('{')
        .context("MLIR `@main` missing function body `{`")?;
    let ret_str = mlir[ret_start..ret_start + body_rel].trim();

    let params_str = &mlir[params_start..params_end];
    let param_spans = split_top_level_commas(params_str);
    ensure!(!param_spans.is_empty(), "MLIR `@main` has zero parameters");
    let ret_inner = ret_str
        .strip_prefix('(')
        .and_then(|s| s.strip_suffix(')'))
        .unwrap_or(ret_str);
    let ret_types: Vec<&str> = split_top_level_commas(ret_inner)
        .into_iter()
        .map(|(s, e)| ret_inner[s..e].trim())
        .collect();
    ensure!(!ret_types.is_empty(), "MLIR `@main` has zero return types");

    for (&in_idx, &out_idx) in &in_to_out {
        ensure!(
            in_idx < param_spans.len(),
            "donated input index {in_idx} out of range (params={})",
            param_spans.len()
        );
        ensure!(
            out_idx < ret_types.len(),
            "aliased output index {out_idx} out of range (outputs={})",
            ret_types.len()
        );
        let (s, e) = param_spans[in_idx];
        let param = params_str[s..e].trim();
        ensure!(
            !param.contains("tf.aliasing_output") && !param.contains('{'),
            "parameter {in_idx} already carries attributes: {param}"
        );
        let (_, param_ty) = param
            .split_once(':')
            .with_context(|| format!("parameter {in_idx} missing type colon: {param}"))?;
        let param_ty = param_ty.trim();
        let ret_ty = ret_types[out_idx];
        ensure!(
            param_ty == ret_ty,
            "donated input {in_idx} type `{param_ty}` differs from output {out_idx} type `{ret_ty}`"
        );
    }

    let mut out = String::with_capacity(mlir.len() + donated_pairs.len() * 32);
    out.push_str(&mlir[..params_start]);
    let mut cursor = 0usize;
    for (idx, (s, e)) in param_spans.into_iter().enumerate() {
        if let Some(&out_idx) = in_to_out.get(&idx) {
            let out_i32 = i32::try_from(out_idx).context("aliased output index overflows i32")?;
            let trimmed_end = s + params_str[s..e].trim_end().len();
            out.push_str(&params_str[cursor..trimmed_end]);
            let _ = write!(out, " {{tf.aliasing_output = {out_i32} : i32}}");
            cursor = trimmed_end;
        }
    }
    out.push_str(&params_str[cursor..]);
    out.push_str(&mlir[params_end..]);
    Ok(out)
}

fn find_matching_delim(s: &str, start: usize, open: char, close: char) -> Option<usize> {
    let mut depth = 1usize;
    let mut angle = 0usize;
    let mut brace = 0usize;
    for (rel, ch) in s[start..].char_indices() {
        match ch {
            '<' => angle += 1,
            '>' => angle = angle.saturating_sub(1),
            '{' => brace += 1,
            '}' => brace = brace.saturating_sub(1),
            c if angle == 0 && brace == 0 && c == open => depth += 1,
            c if angle == 0 && brace == 0 && c == close => {
                depth -= 1;
                if depth == 0 {
                    return Some(start + rel);
                }
            }
            _ => {}
        }
    }
    None
}

fn split_top_level_commas(s: &str) -> Vec<(usize, usize)> {
    if s.trim().is_empty() {
        return Vec::new();
    }
    let mut spans = Vec::new();
    let mut start = 0usize;
    let mut paren = 0usize;
    let mut angle = 0usize;
    let mut brace = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' => paren += 1,
            ')' => paren = paren.saturating_sub(1),
            '<' => angle += 1,
            '>' => angle = angle.saturating_sub(1),
            '{' => brace += 1,
            '}' => brace = brace.saturating_sub(1),
            ',' if paren == 0 && angle == 0 && brace == 0 => {
                spans.push((start, idx));
                start = idx + 1;
            }
            _ => {}
        }
    }
    spans.push((start, s.len()));
    spans
}

fn sorted_aliased_inputs(donated_pairs: &[(usize, usize)]) -> Result<Vec<i64>> {
    let mut out = Vec::with_capacity(donated_pairs.len());
    for &(in_idx, _) in donated_pairs {
        out.push(i64::try_from(in_idx).context("donated input index overflows i64")?);
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

fn resolve_non_donatable_indices(
    aliased_inputs: &[i64],
    donated_mask: &[bool],
) -> Result<Vec<i64>> {
    for (idx, &donated) in donated_mask.iter().enumerate() {
        if donated {
            let idx_i64 = i64::try_from(idx).context("input index overflows i64")?;
            ensure!(
                aliased_inputs.binary_search(&idx_i64).is_ok(),
                "input {idx} passed as ExecInput::Donated, but executable was not compiled with aliasing on input {idx}"
            );
        }
    }
    let mut non_donatable = Vec::new();
    for &aliased in aliased_inputs {
        let idx = usize::try_from(aliased).context("negative aliased input index")?;
        if idx >= donated_mask.len() || !donated_mask[idx] {
            non_donatable.push(aliased);
        }
    }
    Ok(non_donatable)
}

fn hash_len_prefixed(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

fn hash_attr_value(hasher: &mut Sha256, val: &AttrValue) {
    match val {
        AttrValue::String(s) => {
            hasher.update([0u8]);
            hash_len_prefixed(hasher, s.as_bytes());
        }
        AttrValue::Int64(v) => {
            hasher.update([1u8]);
            hasher.update(v.to_le_bytes());
        }
        AttrValue::Int64List(vs) => {
            hasher.update([2u8]);
            hasher.update((vs.len() as u64).to_le_bytes());
            for v in vs {
                hasher.update(v.to_le_bytes());
            }
        }
        AttrValue::Float(v) => {
            hasher.update([3u8]);
            hasher.update(v.to_bits().to_le_bytes());
        }
        AttrValue::Bool(v) => {
            hasher.update([4u8, u8::from(*v)]);
        }
    }
}

/// Deterministic SHA-256 disk-cache key scoping a compiled PJRT executable to device identity, env flags, and MLIR.
pub fn executable_cache_key(attrs: &DeviceAttributes, mlir: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"ff-pjrt-cache-v2\0");
    hasher.update(attrs.pjrt_major.to_le_bytes());
    hasher.update(attrs.pjrt_minor.to_le_bytes());
    hasher.update((attrs.total_devices as u64).to_le_bytes());
    hasher.update((attrs.addressable_devices as u64).to_le_bytes());
    hasher.update(attrs.device_id.to_le_bytes());
    hash_len_prefixed(&mut hasher, attrs.platform_name.as_bytes());
    hash_len_prefixed(&mut hasher, attrs.platform_version.as_bytes());
    hash_len_prefixed(&mut hasher, attrs.chip_kind.as_bytes());
    hasher.update((attrs.device_attributes.len() as u64).to_le_bytes());
    for (k, v) in &attrs.device_attributes {
        hash_len_prefixed(&mut hasher, k.as_bytes());
        hash_attr_value(&mut hasher, v);
    }
    for env_key in ["XLA_FLAGS", "LIBTPU_INIT_ARGS"] {
        hash_len_prefixed(&mut hasher, env_key.as_bytes());
        match std::env::var_os(env_key) {
            Some(val) => {
                hasher.update([1u8]);
                hash_len_prefixed(&mut hasher, val.as_encoded_bytes());
            }
            None => hasher.update([0u8]),
        }
    }
    hash_len_prefixed(&mut hasher, mlir.as_bytes());
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

fn write_cache_file_atomic(
    cache_dir: &Path,
    cache_path: &Path,
    key: &str,
    payload: &[u8],
) -> Result<()> {
    fs::create_dir_all(cache_dir)
        .with_context(|| format!("create PJRT cache dir {}", cache_dir.display()))?;
    let seq = CACHE_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = cache_dir.join(format!(".{key}.{}.{seq}.tmp", std::process::id()));
    if let Err(err) = fs::write(&tmp_path, payload) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err)
            .with_context(|| format!("write temporary PJRT cache file {}", tmp_path.display()));
    }
    if let Err(err) = fs::rename(&tmp_path, cache_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err).with_context(|| {
            format!(
                "commit PJRT cache file {} -> {}",
                tmp_path.display(),
                cache_path.display()
            )
        });
    }
    Ok(())
}

fn checked_elements(dims: &[i64]) -> Result<usize> {
    let mut total: usize = 1;
    for &d in dims {
        let u = usize::try_from(d).with_context(|| format!("negative dimension {d}"))?;
        total = total
            .checked_mul(u)
            .with_context(|| format!("dimension product overflows usize: {dims:?}"))?;
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_target_memory_and_client_identity_reject_null_and_foreign_handles() -> Result<()> {
        let mut dev_slot = 1u8;
        let mut default_mem_slot = 2u8;
        let mut pinned_mem_slot = 3u8;
        let mut foreign_mem_slot = 4u8;

        let dev_ptr = ptr::from_mut(&mut dev_slot).cast::<c_void>();
        let default_ptr = ptr::from_mut(&mut default_mem_slot).cast::<c_void>();
        let pinned_ptr = ptr::from_mut(&mut pinned_mem_slot).cast::<c_void>();
        let foreign_ptr = ptr::from_mut(&mut foreign_mem_slot).cast::<c_void>();

        let mems = [
            MemoryKindInfo {
                kind: "device".into(),
                handle: default_ptr,
            },
            MemoryKindInfo {
                kind: "pinned_host".into(),
                handle: pinned_ptr,
            },
        ];
        let null_info = MemoryKindInfo {
            kind: "pinned_host".into(),
            handle: ptr::null_mut(),
        };
        let foreign_info = MemoryKindInfo {
            kind: "pinned_host".into(),
            handle: foreign_ptr,
        };

        assert!(collect_valid_memories(ptr::null_mut(), slice::from_ref(&mems[1])).is_err());
        assert!(collect_valid_memories(default_ptr, slice::from_ref(&null_info)).is_err());

        let valid = collect_valid_memories(default_ptr, &mems)?;
        assert_eq!(valid, vec![default_ptr, pinned_ptr]);

        assert_eq!(
            resolve_target_memory_handle(dev_ptr, &valid, None)?,
            (dev_ptr, ptr::null_mut())
        );
        assert!(resolve_target_memory_handle(ptr::null_mut(), &valid, None).is_err());
        assert_eq!(
            resolve_target_memory_handle(dev_ptr, &valid, Some(&mems[0]))?,
            (ptr::null_mut(), default_ptr)
        );
        assert_eq!(
            resolve_target_memory_handle(dev_ptr, &valid, Some(&mems[1]))?,
            (ptr::null_mut(), pinned_ptr)
        );

        let null_err = resolve_target_memory_handle(dev_ptr, &[ptr::null_mut()], Some(&null_info))
            .expect_err("null memory handle must be rejected")
            .to_string();
        assert!(null_err.contains("null"), "{null_err}");

        let foreign_err = resolve_target_memory_handle(dev_ptr, &valid, Some(&foreign_info))
            .expect_err("foreign memory handle must be rejected")
            .to_string();
        assert!(foreign_err.contains("pinned_host"), "{foreign_err}");

        let client_a = Rc::new(0x1111usize);
        let client_a_clone = Rc::clone(&client_a);
        let client_b = Rc::new(0x1111usize);
        ensure_same_client(&client_a, &client_a_clone, "copy_buffer_to_default_hbm")?;
        let client_err = ensure_same_client(&client_a, &client_b, "copy_buffer_to_default_hbm")
            .expect_err("cross-client buffer must be rejected")
            .to_string();
        assert!(
            client_err.contains("copy_buffer_to_default_hbm")
                && client_err.contains("different PJRT client"),
            "{client_err}"
        );
        Ok(())
    }

    #[test]
    fn dma_mapped_size_and_dedicated_mmap_lifecycle() -> Result<()> {
        let max_isize = isize::MAX as usize;

        assert!(dma_mapped_size(0, 4096).is_err());
        assert!(dma_mapped_size(1, 0).is_err());
        assert!(dma_mapped_size(1, 3000).is_err());
        assert!(dma_mapped_size(max_isize + 1, 4096).is_err());
        assert!(dma_mapped_size(usize::MAX, 4096).is_err());
        assert!(dma_mapped_size(max_isize, 4096).is_err());
        assert!(dma_mapped_size(max_isize - 4094, 4096).is_err());
        assert!(dma_mapped_size(max_isize - 65534, 65536).is_err());
        assert!(alloc_host_dma_region(0).is_err());
        assert!(alloc_host_dma_region(max_isize + 1).is_err());

        assert_eq!(dma_mapped_size(1, 4096)?, 4096);
        assert_eq!(dma_mapped_size(4096, 4096)?, 4096);
        assert_eq!(dma_mapped_size(4097, 4096)?, 8192);
        assert_eq!(dma_mapped_size(max_isize - 4095, 4096)?, max_isize - 4095);
        assert_eq!(dma_mapped_size(1, 65536)?, 65536);
        assert_eq!(dma_mapped_size(65536, 65536)?, 65536);
        assert_eq!(dma_mapped_size(65537, 65536)?, 131_072);
        assert_eq!(
            dma_mapped_size(max_isize - 65535, 65536)?,
            max_isize - 65535
        );

        let page_size = os_page_size()?;
        assert!(page_size.is_power_of_two());
        let req_len = page_size + (page_size / 2).max(1);
        let region = alloc_host_dma_region(req_len)?;
        assert!(!region.ptr.is_null());
        assert!((region.ptr as usize).is_multiple_of(page_size));
        assert_eq!(region.mapped_len, page_size * 2);
        if region.mlocked {
            assert_eq!(region.mlock_errno, 0);
        } else {
            assert_ne!(region.mlock_errno, 0);
        }

        {
            let bytes =
                unsafe { slice::from_raw_parts_mut(region.ptr.cast::<u8>(), region.mapped_len) };
            assert!(bytes.iter().all(|&b| b == 0));
            bytes[0] = 0x5a;
            bytes[page_size] = 0xa5;
            bytes[req_len - 1] = 0x3c;
            assert_eq!(bytes[0], 0x5a);
            assert_eq!(bytes[page_size], 0xa5);
            assert_eq!(bytes[req_len - 1], 0x3c);
        }

        // Failed dma_unmap retains the mapping rather than unmapping memory device DMA may access.
        let released_on_err = unsafe {
            release_host_dma_region_if_unmapped(
                region.ptr,
                region.mapped_len,
                region.mlocked,
                false,
            )
        };
        assert!(!released_on_err);
        {
            let retained =
                unsafe { slice::from_raw_parts(region.ptr.cast::<u8>(), region.mapped_len) };
            assert_eq!(retained[0], 0x5a);
            assert_eq!(retained[page_size], 0xa5);
            assert_eq!(retained[req_len - 1], 0x3c);
        }

        let released_on_ok = unsafe {
            release_host_dma_region_if_unmapped(region.ptr, region.mapped_len, region.mlocked, true)
        };
        assert!(released_on_ok);
        Ok(())
    }

    fn stats_with_peak(peak: i64) -> CompiledMemoryStats {
        CompiledMemoryStats {
            generated_code_size_in_bytes: 0,
            argument_size_in_bytes: 0,
            output_size_in_bytes: 0,
            alias_size_in_bytes: 0,
            temp_size_in_bytes: 0,
            host_generated_code_size_in_bytes: 0,
            host_argument_size_in_bytes: 0,
            host_output_size_in_bytes: 0,
            host_alias_size_in_bytes: 0,
            host_temp_size_in_bytes: 0,
            peak_memory_in_bytes: peak,
            total_size_in_bytes: 0,
            total_allocation_bytes: 0,
            indefinite_allocations: 0,
            peak_unpadded_heap_bytes: 0,
        }
    }

    #[test]
    fn validated_compiled_peak_rejects_zero_negative_and_under_weight_stats() -> Result<()> {
        let weight_bytes = 770_725_376u64;
        for bad_peak in [-1i64, 0, (weight_bytes - 1) as i64, weight_bytes as i64] {
            let err = validated_compiled_peak_bytes(
                &stats_with_peak(bad_peak),
                weight_bytes,
                "image DiT block",
            )
            .expect_err("non-positive or under-weight peak must error instead of falling back")
            .to_string();
            assert!(err.contains("image DiT block"), "{err}");
        }
        assert_eq!(
            validated_compiled_peak_bytes(
                &stats_with_peak(908_743_680),
                weight_bytes,
                "image DiT block",
            )?,
            908_743_680
        );
        Ok(())
    }

    #[test]
    fn annotate_mlir_input_aliasing_validates_types_and_preserves_body() -> Result<()> {
        let mlir = "\
module @ff_block {
  func.func public @main(
    %x: tensor<4096x5376xbf16>,
    %w: tensor<5376x5376xbf16>
  ) -> tensor<4096x5376xbf16> {
    func.return %x : tensor<4096x5376xbf16>
  }
}";
        let annotated = annotate_mlir_input_aliasing(mlir, &[(0, 0)])?;
        assert!(annotated.contains("%x: tensor<4096x5376xbf16> {tf.aliasing_output = 0 : i32},"));
        assert!(annotated.contains("%w: tensor<5376x5376xbf16>\n"));
        assert!(annotated.ends_with("func.return %x : tensor<4096x5376xbf16>\n  }\n}"));

        // Multi-output tuple aliasing.
        let tuple_mlir = "module @m {\n  func.func public @main(%a: tensor<4xf32>, %b: tensor<8xbf16>) -> (tensor<8xbf16>, tensor<4xf32>) {\n    func.return %b, %a : tensor<8xbf16>, tensor<4xf32>\n  }\n}";
        let tuple_ann = annotate_mlir_input_aliasing(tuple_mlir, &[(0, 1), (1, 0)])?;
        assert!(tuple_ann.contains("%a: tensor<4xf32> {tf.aliasing_output = 1 : i32},"));
        assert!(tuple_ann.contains("%b: tensor<8xbf16> {tf.aliasing_output = 0 : i32})"));

        // Mismatched type, duplicate input/output, out-of-range, and pre-aliased param must error.
        assert!(annotate_mlir_input_aliasing(mlir, &[(1, 0)]).is_err());
        assert!(annotate_mlir_input_aliasing(mlir, &[(0, 0), (0, 0)]).is_err());
        assert!(annotate_mlir_input_aliasing(mlir, &[(2, 0)]).is_err());
        assert!(annotate_mlir_input_aliasing(mlir, &[(0, 1)]).is_err());
        assert!(annotate_mlir_input_aliasing(&annotated, &[(0, 0)]).is_err());
        assert!(annotate_mlir_input_aliasing(&annotated, &[]).is_err());
        let pre_aliased_other = mlir.replace(
            "%x: tensor<4096x5376xbf16>,",
            "%x: tensor<4096x5376xbf16> {mhlo.aliasing_output = 0 : i32},",
        );
        assert!(annotate_mlir_input_aliasing(&pre_aliased_other, &[(1, 0)]).is_err());
        let donor_mlir = mlir.replace(
            "%x: tensor<4096x5376xbf16>,",
            "%x: tensor<4096x5376xbf16> {jax.buffer_donor = true},",
        );
        assert!(ensure_no_preexisting_aliasing(&donor_mlir).is_err());
        validate_pred_bytes(&[0, 1, 0, 1], 4)?;
        assert!(validate_pred_bytes(&[0, 2, 0, 1], 4).is_err());
        assert!(validate_pred_bytes(&[0, 1], 4).is_err());
        Ok(())
    }

    #[test]
    fn resolve_non_donatable_indices_protects_borrowed_and_rejects_unaliased() -> Result<()> {
        let aliased = [0i64, 2i64];
        assert_eq!(
            resolve_non_donatable_indices(&aliased, &[false, false, false])?,
            vec![0, 2]
        );
        assert_eq!(
            resolve_non_donatable_indices(&aliased, &[true, false, false])?,
            vec![2]
        );
        assert_eq!(
            resolve_non_donatable_indices(&aliased, &[true, false, true])?,
            Vec::<i64>::new()
        );
        let err = resolve_non_donatable_indices(&aliased, &[false, true, false])
            .expect_err("donating an unaliased input must error")
            .to_string();
        assert!(err.contains("input 1"), "{err}");
        Ok(())
    }

    #[test]
    fn executable_cache_key_discriminates_device_version_and_mlir() {
        let base_attrs = DeviceAttributes {
            pjrt_major: 0,
            pjrt_minor: 58,
            pjrt_api_struct_size: 960,
            platform_name: "tpu".into(),
            platform_version: "PJRT C API\nlibtpu version 0.0.1".into(),
            plugin_attributes: BTreeMap::new(),
            total_devices: 1,
            addressable_devices: 1,
            device_id: 0,
            local_hardware_id: 0,
            chip_kind: "TPU v6e".into(),
            debug_string: "TPU_0".into(),
            device_attributes: BTreeMap::new(),
            default_memory_kind: "device".into(),
            addressable_memories: Vec::new(),
            memory_stats: MemoryStats {
                bytes_in_use: 0,
                peak_bytes_in_use: None,
                num_allocs: None,
                largest_alloc_size: None,
                bytes_limit: Some(32 * 1024 * 1024 * 1024),
                bytes_reserved: None,
                peak_bytes_reserved: None,
                bytes_reservable_limit: None,
                largest_free_block_bytes: None,
                pool_bytes: None,
                peak_pool_bytes: None,
                peak_allocated_bytes: None,
            },
        };
        let mlir_a = "module @a { func.func public @main(%x: tensor<4xf32>) -> tensor<4xf32> { func.return %x : tensor<4xf32> } }";
        let mlir_b = "module @b { func.func public @main(%x: tensor<4xf32>) -> tensor<4xf32> { func.return %x : tensor<4xf32> } }";
        let k0 = executable_cache_key(&base_attrs, mlir_a);
        assert_eq!(k0.len(), 64);
        assert_eq!(k0, executable_cache_key(&base_attrs, mlir_a));
        assert_ne!(k0, executable_cache_key(&base_attrs, mlir_b));

        let mut diff_chip = base_attrs.clone();
        diff_chip.chip_kind = "TPU v5 lite".into();
        assert_ne!(k0, executable_cache_key(&diff_chip, mlir_a));

        let mut diff_ver = base_attrs.clone();
        diff_ver.platform_version = "PJRT C API\nlibtpu version 0.0.2".into();
        assert_ne!(k0, executable_cache_key(&diff_ver, mlir_a));

        let mut diff_dev = base_attrs.clone();
        diff_dev.device_id = 1;
        assert_ne!(k0, executable_cache_key(&diff_dev, mlir_a));

        let mut diff_minor = base_attrs.clone();
        diff_minor.pjrt_minor = 59;
        assert_ne!(k0, executable_cache_key(&diff_minor, mlir_a));

        let mut diff_total = base_attrs.clone();
        diff_total.total_devices = 4;
        assert_ne!(k0, executable_cache_key(&diff_total, mlir_a));

        let mut diff_attr = base_attrs.clone();
        diff_attr
            .device_attributes
            .insert("core_count".into(), AttrValue::Int64(2));
        assert_ne!(k0, executable_cache_key(&diff_attr, mlir_a));

        // Length-prefixed framing prevents field-boundary collisions.
        let mut frame_a = base_attrs.clone();
        frame_a.platform_name = "a\0b".into();
        frame_a.platform_version = "c".into();
        let mut frame_b = base_attrs;
        frame_b.platform_name = "a".into();
        frame_b.platform_version = "b\0c".into();
        assert_ne!(
            executable_cache_key(&frame_a, mlir_a),
            executable_cache_key(&frame_b, mlir_a)
        );
    }
}
