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
        aliased_inputs: Vec<i64>,
    ) -> Result<TpuExecutable> {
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
        let (device, memory) = match target_memory {
            Some(info) => (ptr::null_mut(), info.handle),
            None => (self.device, ptr::null_mut()),
        };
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
        let (device, memory) = match target_memory {
            Some(info) => (ptr::null_mut(), info.handle),
            None => (self.device, ptr::null_mut()),
        };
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
        let (device, memory) = match target_memory {
            Some(info) => (ptr::null_mut(), info.handle),
            None => (self.device, ptr::null_mut()),
        };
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
        let (device, memory) = match target_memory {
            Some(info) => (ptr::null_mut(), info.handle),
            None => (self.device, ptr::null_mut()),
        };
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

    pub fn copy_buffer_to_default_hbm(&self, src: &TpuBuffer) -> Result<TpuBuffer> {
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
        ensure!(len > 0, "DMA-mapped buffer length must be positive");
        let mut raw: *mut c_void = ptr::null_mut();
        // SAFETY: 4096-byte page alignment is a power of two and multiple of sizeof(void*).
        let rc = unsafe { libc::posix_memalign(&mut raw, 4096, len) };
        if rc != 0 || raw.is_null() {
            bail!("posix_memalign(4096, {len}) failed: errno={rc}");
        }
        // Touch pages and attempt mlock (non-fatal if RLIMIT_MEMLOCK denies it; status is reported).
        unsafe { ptr::write_bytes(raw as *mut u8, 0, len) };
        let mlock_rc = unsafe { libc::mlock(raw, len) };
        let mlocked = mlock_rc == 0;
        let mlock_errno = if mlocked {
            0
        } else {
            std::io::Error::last_os_error().raw_os_error().unwrap_or(-1)
        };
        if let Err(err) = unsafe { self.inner.api.dma_map(self.inner.client, raw, len) } {
            if mlocked {
                unsafe { libc::munlock(raw, len) };
            }
            unsafe { libc::free(raw) };
            return Err(err);
        }
        Ok(DmaMappedHostBuffer {
            inner: Rc::clone(&self.inner),
            ptr: raw,
            len,
            mlocked,
            mlock_errno,
        })
    }
}

pub struct DmaMappedHostBuffer {
    inner: Rc<ClientInner>,
    ptr: *mut c_void,
    len: usize,
    pub mlocked: bool,
    pub mlock_errno: i32,
}

impl DmaMappedHostBuffer {
    pub fn as_slice(&self) -> &[u8] {
        unsafe { slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { slice::from_raw_parts_mut(self.ptr as *mut u8, self.len) }
    }
}

impl Drop for DmaMappedHostBuffer {
    fn drop(&mut self) {
        let _ = unsafe { self.inner.api.dma_unmap(self.inner.client, self.ptr) };
        if self.mlocked {
            unsafe { libc::munlock(self.ptr, self.len) };
        }
        unsafe { libc::free(self.ptr) };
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
                    handles.push(b.handle);
                    donated_mask.push(false);
                }
                ExecInput::Donated(b) => {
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

/// Attaches `{tf.aliasing_output = out_idx : i32}` to every `(in_idx, out_idx)` argument of
/// `func.func public @main(...)`, verifying unique indices and identical input/output tensor types.
pub fn annotate_mlir_input_aliasing(
    mlir: &str,
    donated_pairs: &[(usize, usize)],
) -> Result<String> {
    if donated_pairs.is_empty() {
        return Ok(mlir.to_owned());
    }
    let mut in_to_out = BTreeMap::new();
    let mut seen_outputs = BTreeSet::new();
    for &(in_idx, out_idx) in donated_pairs {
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
            let trimmed_end = s + params_str[s..e].trim_end().len();
            out.push_str(&params_str[cursor..trimmed_end]);
            let _ = write!(out, " {{tf.aliasing_output = {out_idx} : i32}}");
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

/// Deterministic SHA-256 disk-cache key scoping a compiled PJRT executable to device identity and MLIR.
pub fn executable_cache_key(attrs: &DeviceAttributes, mlir: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"ff-pjrt-cache-v1\0");
    hasher.update(attrs.platform_name.as_bytes());
    hasher.update(b"\0");
    hasher.update(attrs.platform_version.as_bytes());
    hasher.update(b"\0");
    hasher.update(attrs.chip_kind.as_bytes());
    hasher.update(b"\0");
    hasher.update(attrs.device_id.to_le_bytes());
    hasher.update(b"\0");
    hasher.update(mlir.as_bytes());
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

        let mut diff_dev = base_attrs;
        diff_dev.device_id = 1;
        assert_ne!(k0, executable_cache_key(&diff_dev, mlir_a));
    }
}
