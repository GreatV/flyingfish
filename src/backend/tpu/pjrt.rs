//! Minimal FFI bindings to the official OpenXLA PJRT C API (`xla/pjrt/c/pjrt_c_api.h`).

mod abi;
mod helpers;

pub(crate) use abi::PJRT_API_MAJOR_EXPECTED;
use abi::*;
use anyhow::{Context, Result, bail, ensure};
pub(crate) use helpers::single_device_compile_options;
use helpers::{
    bytes_to_string, checked_bytes_to_string, checked_raw_slice, client_compile_args,
    decode_named_values, deserialize_and_load_args, dlerror_string,
    execute_options_with_non_donatable, row_major_minor_to_major, single_device_execute_args,
};
#[cfg(test)]
use std::slice;
use std::{
    collections::BTreeMap,
    ffi::{CString, c_char, c_int, c_void},
    mem::{offset_of, size_of},
    path::Path,
    ptr,
    sync::{Arc, Mutex},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum BufferType {
    Pred = 1,
    S32 = 4,
    U8 = 6,
    F32 = 11,
    Bf16 = 13,
}

impl BufferType {
    pub const fn byte_width(self) -> usize {
        match self {
            Self::Pred | Self::U8 => 1,
            Self::Bf16 => 2,
            Self::S32 | Self::F32 => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum HostSemantics {
    ImmutableOnlyDuringCall = 0,
    ImmutableUntilTransferCompletes = 1,
}

pub(crate) struct HostBufferSpec<'a> {
    pub data: *const c_void,
    pub buffer_type: BufferType,
    pub dims: &'a [i64],
    pub semantics: HostSemantics,
    pub device: *mut c_void,
    pub memory: *mut c_void,
}

#[derive(Clone, Debug, serde::Serialize)]
#[serde(untagged)]
pub enum AttrValue {
    String(String),
    Int64(i64),
    Int64List(Vec<i64>),
    Float(f32),
    Bool(bool),
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct MemoryStats {
    pub bytes_in_use: i64,
    pub peak_bytes_in_use: Option<i64>,
    pub num_allocs: Option<i64>,
    pub largest_alloc_size: Option<i64>,
    pub bytes_limit: Option<i64>,
    pub bytes_reserved: Option<i64>,
    pub peak_bytes_reserved: Option<i64>,
    pub bytes_reservable_limit: Option<i64>,
    pub largest_free_block_bytes: Option<i64>,
    pub pool_bytes: Option<i64>,
    pub peak_pool_bytes: Option<i64>,
    pub peak_allocated_bytes: Option<i64>,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct CompiledMemoryStats {
    pub generated_code_size_in_bytes: i64,
    pub argument_size_in_bytes: i64,
    pub output_size_in_bytes: i64,
    pub alias_size_in_bytes: i64,
    pub temp_size_in_bytes: i64,
    pub host_generated_code_size_in_bytes: i64,
    pub host_argument_size_in_bytes: i64,
    pub host_output_size_in_bytes: i64,
    pub host_alias_size_in_bytes: i64,
    pub host_temp_size_in_bytes: i64,
    pub peak_memory_in_bytes: i64,
    pub total_size_in_bytes: i64,
    pub total_allocation_bytes: i64,
    pub indefinite_allocations: i64,
    pub peak_unpadded_heap_bytes: i64,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct MemoryKindInfo {
    pub kind: String,
    #[serde(skip)]
    pub(crate) handle: *mut c_void,
}

pub(crate) struct PjrtApi {
    header: *const PjrtApiHeader,
    pub struct_size: usize,
    pub major_version: c_int,
    pub minor_version: c_int,
}

// `PJRT_Api` is a process-static immutable function table returned by `GetPjrtApi`.
unsafe impl Send for PjrtApi {}
unsafe impl Sync for PjrtApi {}

static LOADED_PLUGINS: Mutex<BTreeMap<String, Arc<PjrtApi>>> = Mutex::new(BTreeMap::new());

impl PjrtApi {
    pub(crate) fn load(path: &Path) -> Result<Arc<Self>> {
        let key = path.to_string_lossy().into_owned();
        let mut guard = LOADED_PLUGINS
            .lock()
            .map_err(|_| anyhow::anyhow!("PJRT plugin table mutex poisoned"))?;
        if let Some(existing) = guard.get(&key) {
            return Ok(Arc::clone(existing));
        }

        let c_path = CString::new(key.as_bytes())
            .with_context(|| format!("PJRT library path contains NUL byte: {key}"))?;
        // SAFETY: `c_path` is a valid NUL-terminated path; closed on init failure, kept mapped once cached.
        let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            bail!("dlopen({key}) failed: {}", dlerror_string());
        }
        struct DlHandleGuard(*mut c_void);
        impl Drop for DlHandleGuard {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    // SAFETY: `self.0` is an uncached handle returned by `dlopen`.
                    unsafe { libc::dlclose(self.0) };
                }
            }
        }
        let mut dl_guard = DlHandleGuard(handle);

        let sym_name = c"GetPjrtApi";
        // SAFETY: `handle` is a valid dlopen handle and `sym_name` is NUL-terminated.
        let sym = unsafe { libc::dlsym(handle, sym_name.as_ptr()) };
        if sym.is_null() {
            bail!("dlsym(GetPjrtApi) in {key} failed: {}", dlerror_string());
        }

        // SAFETY: `GetPjrtApi` has C signature `const PJRT_Api* GetPjrtApi()`.
        let get_api = unsafe {
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> *const PjrtApiHeader>(sym)
        };
        let header = unsafe { get_api() };
        ensure!(!header.is_null(), "GetPjrtApi() in {key} returned null");

        // SAFETY: `header` points to the plugin's static `PJRT_Api` table.
        let (struct_size, version) = unsafe { ((*header).struct_size, (*header).version) };
        ensure!(
            struct_size >= size_of::<PjrtApiHeader>(),
            "PJRT_Api struct_size {struct_size} is smaller than header {}",
            size_of::<PjrtApiHeader>()
        );
        ensure!(
            version.major_version == PJRT_API_MAJOR_EXPECTED,
            "unsupported PJRT major version {} (expected {})",
            version.major_version,
            PJRT_API_MAJOR_EXPECTED
        );

        let api = Arc::new(Self {
            header,
            struct_size,
            major_version: version.major_version,
            minor_version: version.minor_version,
        });
        api.plugin_initialize()?;
        dl_guard.0 = ptr::null_mut();
        guard.insert(key, Arc::clone(&api));
        Ok(api)
    }

    fn slot_offset(slot: usize) -> usize {
        debug_assert!(slot >= 3);
        size_of::<PjrtApiHeader>() + (slot - 3) * size_of::<usize>()
    }

    fn raw_fn_ptr(&self, slot: usize, name: &str) -> Result<*const c_void> {
        let offset = Self::slot_offset(slot);
        let needed = offset + size_of::<usize>();
        ensure!(
            self.struct_size >= needed,
            "PJRT_Api struct_size {} too small for {name} (slot {slot}, needs {needed})",
            self.struct_size
        );
        // SAFETY: `offset + size_of::<usize>() <= self.struct_size` and 8-byte aligned.
        let fp = unsafe { *((self.header as *const u8).add(offset) as *const *const c_void) };
        ensure!(!fp.is_null(), "PJRT_Api function pointer {name} is null");
        Ok(fp)
    }

    unsafe fn call_status<A>(&self, slot: usize, name: &str, args: &mut A) -> Result<()> {
        let fp = self.raw_fn_ptr(slot, name)?;
        // SAFETY: caller matches `A` to the PJRT C API signature for `slot`.
        let f = unsafe {
            std::mem::transmute::<*const c_void, unsafe extern "C" fn(*mut A) -> *mut c_void>(fp)
        };
        let err = unsafe { f(args as *mut A) };
        self.check_error(err, name)
    }

    pub(crate) fn check_error(&self, err: *mut c_void, context: &str) -> Result<()> {
        if err.is_null() {
            return Ok(());
        }
        let message = self.error_message(err);
        let code = self.error_code(err);
        self.destroy_error(err);
        bail!("PJRT {context} failed (code={code}): {message}");
    }

    fn error_message(&self, err: *const c_void) -> String {
        let Ok(fp) = self.raw_fn_ptr(SLOT_ERROR_MESSAGE, "PJRT_Error_Message") else {
            return "<PJRT_Error_Message unavailable>".into();
        };
        let f = unsafe {
            std::mem::transmute::<*const c_void, unsafe extern "C" fn(*mut PjrtErrorMessageArgs)>(
                fp,
            )
        };
        let mut args = PjrtErrorMessageArgs {
            struct_size: offset_of!(PjrtErrorMessageArgs, message_size) + size_of::<usize>(),
            extension_start: ptr::null_mut(),
            error: err,
            message: ptr::null(),
            message_size: 0,
        };
        unsafe { f(&mut args) };
        bytes_to_string(args.message, args.message_size)
    }

    fn error_code(&self, err: *const c_void) -> c_int {
        let Ok(fp) = self.raw_fn_ptr(SLOT_ERROR_GET_CODE, "PJRT_Error_GetCode") else {
            return -1;
        };
        let f = unsafe {
            std::mem::transmute::<
                *const c_void,
                unsafe extern "C" fn(*mut PjrtErrorGetCodeArgs) -> *mut c_void,
            >(fp)
        };
        let mut args = PjrtErrorGetCodeArgs {
            struct_size: offset_of!(PjrtErrorGetCodeArgs, code) + size_of::<c_int>(),
            extension_start: ptr::null_mut(),
            error: err,
            code: -1,
        };
        let sub_err = unsafe { f(&mut args) };
        if !sub_err.is_null() {
            self.destroy_error(sub_err);
            return -1;
        }
        args.code
    }

    fn destroy_error(&self, err: *mut c_void) {
        if let Ok(fp) = self.raw_fn_ptr(SLOT_ERROR_DESTROY, "PJRT_Error_Destroy") {
            let f = unsafe {
                std::mem::transmute::<*const c_void, unsafe extern "C" fn(*mut PjrtErrorDestroyArgs)>(
                    fp,
                )
            };
            let mut args = PjrtErrorDestroyArgs {
                struct_size: offset_of!(PjrtErrorDestroyArgs, error) + size_of::<*mut c_void>(),
                extension_start: ptr::null_mut(),
                error: err,
            };
            unsafe { f(&mut args) };
        }
    }

    fn plugin_initialize(&self) -> Result<()> {
        let mut args = PjrtPluginInitializeArgs {
            struct_size: offset_of!(PjrtPluginInitializeArgs, extension_start)
                + size_of::<*mut c_void>(),
            extension_start: ptr::null_mut(),
        };
        unsafe { self.call_status(SLOT_PLUGIN_INITIALIZE, "PJRT_Plugin_Initialize", &mut args) }
    }

    pub(crate) fn plugin_attributes(&self) -> Result<BTreeMap<String, AttrValue>> {
        let mut args = PjrtPluginAttributesArgs {
            struct_size: offset_of!(PjrtPluginAttributesArgs, num_attributes) + size_of::<usize>(),
            extension_start: ptr::null_mut(),
            attributes: ptr::null(),
            num_attributes: 0,
        };
        unsafe { self.call_status(SLOT_PLUGIN_ATTRIBUTES, "PJRT_Plugin_Attributes", &mut args)? };
        decode_named_values(args.attributes, args.num_attributes)
    }

    pub(crate) fn await_and_destroy_event(&self, event: *mut c_void, context: &str) -> Result<()> {
        if event.is_null() {
            return Ok(());
        }
        let mut await_args = PjrtEventArgs {
            struct_size: offset_of!(PjrtEventArgs, event) + size_of::<*mut c_void>(),
            extension_start: ptr::null_mut(),
            event,
        };
        // PJRT_Event_Await blocks until ready and returns the event error status directly.
        let await_res =
            unsafe { self.call_status(SLOT_EVENT_AWAIT, "PJRT_Event_Await", &mut await_args) };

        let mut destroy_args = PjrtEventArgs {
            struct_size: offset_of!(PjrtEventArgs, event) + size_of::<*mut c_void>(),
            extension_start: ptr::null_mut(),
            event,
        };
        let _ = unsafe {
            self.call_status(SLOT_EVENT_DESTROY, "PJRT_Event_Destroy", &mut destroy_args)
        };

        await_res.with_context(|| format!("await {context}"))
    }

    pub(crate) fn create_client(&self) -> Result<*mut c_void> {
        let mut args = PjrtClientCreateArgs {
            struct_size: offset_of!(PjrtClientCreateArgs, kv_try_get_user_arg)
                + size_of::<*mut c_void>(),
            extension_start: ptr::null_mut(),
            create_options: ptr::null(),
            num_options: 0,
            kv_get_callback: ptr::null(),
            kv_get_user_arg: ptr::null_mut(),
            kv_put_callback: ptr::null(),
            kv_put_user_arg: ptr::null_mut(),
            client: ptr::null_mut(),
            kv_try_get_callback: ptr::null(),
            kv_try_get_user_arg: ptr::null_mut(),
        };
        unsafe { self.call_status(SLOT_CLIENT_CREATE, "PJRT_Client_Create", &mut args)? };
        ensure!(
            !args.client.is_null(),
            "PJRT_Client_Create returned null client"
        );
        Ok(args.client)
    }

    pub(crate) fn destroy_client(&self, client: *mut c_void) {
        if client.is_null() {
            return;
        }
        let mut args = PjrtClientDestroyArgs {
            struct_size: offset_of!(PjrtClientDestroyArgs, client) + size_of::<*mut c_void>(),
            extension_start: ptr::null_mut(),
            client,
        };
        let _ = unsafe { self.call_status(SLOT_CLIENT_DESTROY, "PJRT_Client_Destroy", &mut args) };
    }

    pub(crate) fn client_platform_name(&self, client: *mut c_void) -> Result<String> {
        let mut args = PjrtClientStringArgs {
            struct_size: offset_of!(PjrtClientStringArgs, size) + size_of::<usize>(),
            extension_start: ptr::null_mut(),
            client,
            data: ptr::null(),
            size: 0,
        };
        unsafe {
            self.call_status(
                SLOT_CLIENT_PLATFORM_NAME,
                "PJRT_Client_PlatformName",
                &mut args,
            )?
        };
        checked_bytes_to_string(args.data, args.size, "PJRT_Client_PlatformName")
    }

    pub(crate) fn client_platform_version(&self, client: *mut c_void) -> Result<String> {
        let mut args = PjrtClientStringArgs {
            struct_size: offset_of!(PjrtClientStringArgs, size) + size_of::<usize>(),
            extension_start: ptr::null_mut(),
            client,
            data: ptr::null(),
            size: 0,
        };
        unsafe {
            self.call_status(
                SLOT_CLIENT_PLATFORM_VERSION,
                "PJRT_Client_PlatformVersion",
                &mut args,
            )?
        };
        checked_bytes_to_string(args.data, args.size, "PJRT_Client_PlatformVersion")
    }

    pub(crate) fn client_devices(
        &self,
        client: *mut c_void,
        addressable_only: bool,
    ) -> Result<Vec<*mut c_void>> {
        let (slot, name) = if addressable_only {
            (
                SLOT_CLIENT_ADDRESSABLE_DEVICES,
                "PJRT_Client_AddressableDevices",
            )
        } else {
            (SLOT_CLIENT_DEVICES, "PJRT_Client_Devices")
        };
        let mut args = PjrtClientDevicesArgs {
            struct_size: offset_of!(PjrtClientDevicesArgs, num_devices) + size_of::<usize>(),
            extension_start: ptr::null_mut(),
            client,
            devices: ptr::null(),
            num_devices: 0,
        };
        unsafe { self.call_status(slot, name, &mut args)? };
        Ok(unsafe { checked_raw_slice(args.devices, args.num_devices, name)? }.to_vec())
    }

    pub(crate) fn device_description(&self, device: *mut c_void) -> Result<*mut c_void> {
        let mut args = PjrtDeviceGetDescriptionArgs {
            struct_size: offset_of!(PjrtDeviceGetDescriptionArgs, device_description)
                + size_of::<*mut c_void>(),
            extension_start: ptr::null_mut(),
            device,
            device_description: ptr::null_mut(),
        };
        unsafe {
            self.call_status(
                SLOT_DEVICE_GET_DESCRIPTION,
                "PJRT_Device_GetDescription",
                &mut args,
            )?
        };
        ensure!(
            !args.device_description.is_null(),
            "PJRT_Device_GetDescription returned null"
        );
        Ok(args.device_description)
    }

    pub(crate) fn device_local_hardware_id(&self, device: *mut c_void) -> Result<i32> {
        let mut args = PjrtDeviceLocalHardwareIdArgs {
            struct_size: offset_of!(PjrtDeviceLocalHardwareIdArgs, local_hardware_id)
                + size_of::<c_int>(),
            extension_start: ptr::null_mut(),
            device,
            local_hardware_id: -1,
        };
        unsafe {
            self.call_status(
                SLOT_DEVICE_LOCAL_HARDWARE_ID,
                "PJRT_Device_LocalHardwareId",
                &mut args,
            )?
        };
        Ok(args.local_hardware_id)
    }

    pub(crate) fn device_default_memory(&self, device: *mut c_void) -> Result<*mut c_void> {
        let mut args = PjrtDeviceDefaultMemoryArgs {
            struct_size: offset_of!(PjrtDeviceDefaultMemoryArgs, memory) + size_of::<*mut c_void>(),
            extension_start: ptr::null_mut(),
            device,
            memory: ptr::null_mut(),
        };
        unsafe {
            self.call_status(
                SLOT_DEVICE_DEFAULT_MEMORY,
                "PJRT_Device_DefaultMemory",
                &mut args,
            )?
        };
        ensure!(
            !args.memory.is_null(),
            "PJRT_Device_DefaultMemory returned null"
        );
        Ok(args.memory)
    }

    pub(crate) fn device_addressable_memories(
        &self,
        device: *mut c_void,
    ) -> Result<Vec<MemoryKindInfo>> {
        let mut args = PjrtDeviceAddressableMemoriesArgs {
            struct_size: offset_of!(PjrtDeviceAddressableMemoriesArgs, num_memories)
                + size_of::<usize>(),
            extension_start: ptr::null_mut(),
            device,
            memories: ptr::null(),
            num_memories: 0,
        };
        unsafe {
            self.call_status(
                SLOT_DEVICE_ADDRESSABLE_MEMORIES,
                "PJRT_Device_AddressableMemories",
                &mut args,
            )?
        };
        let handles = unsafe {
            checked_raw_slice(
                args.memories,
                args.num_memories,
                "PJRT_Device_AddressableMemories",
            )?
        };
        let mut out = Vec::with_capacity(handles.len());
        for &handle in handles {
            ensure!(
                !handle.is_null(),
                "PJRT_Device_AddressableMemories returned null handle"
            );
            let kind = self.memory_kind(handle)?;
            out.push(MemoryKindInfo { kind, handle });
        }
        Ok(out)
    }

    pub(crate) fn memory_kind(&self, memory: *mut c_void) -> Result<String> {
        let mut args = PjrtMemoryKindArgs {
            struct_size: offset_of!(PjrtMemoryKindArgs, kind_size) + size_of::<usize>(),
            extension_start: ptr::null_mut(),
            memory,
            kind: ptr::null(),
            kind_size: 0,
        };
        unsafe { self.call_status(SLOT_MEMORY_KIND, "PJRT_Memory_Kind", &mut args)? };
        checked_bytes_to_string(args.kind, args.kind_size, "PJRT_Memory_Kind")
    }

    pub(crate) fn device_memory_stats(&self, device: *mut c_void) -> Result<MemoryStats> {
        let mut args = PjrtDeviceMemoryStatsArgs {
            struct_size: offset_of!(PjrtDeviceMemoryStatsArgs, peak_allocated_bytes_is_set)
                + size_of::<u8>(),
            extension_start: ptr::null_mut(),
            device,
            bytes_in_use: 0,
            peak_bytes_in_use: 0,
            peak_bytes_in_use_is_set: 0,
            num_allocs: 0,
            num_allocs_is_set: 0,
            largest_alloc_size: 0,
            largest_alloc_size_is_set: 0,
            bytes_limit: 0,
            bytes_limit_is_set: 0,
            bytes_reserved: 0,
            bytes_reserved_is_set: 0,
            peak_bytes_reserved: 0,
            peak_bytes_reserved_is_set: 0,
            bytes_reservable_limit: 0,
            bytes_reservable_limit_is_set: 0,
            largest_free_block_bytes: 0,
            largest_free_block_bytes_is_set: 0,
            pool_bytes: 0,
            pool_bytes_is_set: 0,
            peak_pool_bytes: 0,
            peak_pool_bytes_is_set: 0,
            peak_allocated_bytes: 0,
            peak_allocated_bytes_is_set: 0,
        };
        unsafe {
            self.call_status(
                SLOT_DEVICE_MEMORY_STATS,
                "PJRT_Device_MemoryStats",
                &mut args,
            )?
        };
        Ok(MemoryStats {
            bytes_in_use: args.bytes_in_use,
            peak_bytes_in_use: (args.peak_bytes_in_use_is_set != 0)
                .then_some(args.peak_bytes_in_use),
            num_allocs: (args.num_allocs_is_set != 0).then_some(args.num_allocs),
            largest_alloc_size: (args.largest_alloc_size_is_set != 0)
                .then_some(args.largest_alloc_size),
            bytes_limit: (args.bytes_limit_is_set != 0).then_some(args.bytes_limit),
            bytes_reserved: (args.bytes_reserved_is_set != 0).then_some(args.bytes_reserved),
            peak_bytes_reserved: (args.peak_bytes_reserved_is_set != 0)
                .then_some(args.peak_bytes_reserved),
            bytes_reservable_limit: (args.bytes_reservable_limit_is_set != 0)
                .then_some(args.bytes_reservable_limit),
            largest_free_block_bytes: (args.largest_free_block_bytes_is_set != 0)
                .then_some(args.largest_free_block_bytes),
            pool_bytes: (args.pool_bytes_is_set != 0).then_some(args.pool_bytes),
            peak_pool_bytes: (args.peak_pool_bytes_is_set != 0).then_some(args.peak_pool_bytes),
            peak_allocated_bytes: (args.peak_allocated_bytes_is_set != 0)
                .then_some(args.peak_allocated_bytes),
        })
    }

    pub(crate) fn description_id(&self, desc: *mut c_void) -> Result<i32> {
        let mut args = PjrtDeviceDescriptionIdArgs {
            struct_size: offset_of!(PjrtDeviceDescriptionIdArgs, id) + size_of::<c_int>(),
            extension_start: ptr::null_mut(),
            device_description: desc,
            id: -1,
        };
        unsafe {
            self.call_status(
                SLOT_DEVICE_DESCRIPTION_ID,
                "PJRT_DeviceDescription_Id",
                &mut args,
            )?
        };
        Ok(args.id)
    }

    pub(crate) fn description_kind(&self, desc: *mut c_void) -> Result<String> {
        let mut args = PjrtDeviceDescriptionStringArgs {
            struct_size: offset_of!(PjrtDeviceDescriptionStringArgs, size) + size_of::<usize>(),
            extension_start: ptr::null_mut(),
            device_description: desc,
            data: ptr::null(),
            size: 0,
        };
        unsafe {
            self.call_status(
                SLOT_DEVICE_DESCRIPTION_KIND,
                "PJRT_DeviceDescription_Kind",
                &mut args,
            )?
        };
        checked_bytes_to_string(args.data, args.size, "PJRT_DeviceDescription_Kind")
    }

    pub(crate) fn description_debug_string(&self, desc: *mut c_void) -> Result<String> {
        let mut args = PjrtDeviceDescriptionStringArgs {
            struct_size: offset_of!(PjrtDeviceDescriptionStringArgs, size) + size_of::<usize>(),
            extension_start: ptr::null_mut(),
            device_description: desc,
            data: ptr::null(),
            size: 0,
        };
        unsafe {
            self.call_status(
                SLOT_DEVICE_DESCRIPTION_DEBUG_STRING,
                "PJRT_DeviceDescription_DebugString",
                &mut args,
            )?
        };
        checked_bytes_to_string(args.data, args.size, "PJRT_DeviceDescription_DebugString")
    }

    pub(crate) fn description_attributes(
        &self,
        desc: *mut c_void,
    ) -> Result<BTreeMap<String, AttrValue>> {
        let mut args = PjrtDeviceDescriptionAttributesArgs {
            struct_size: offset_of!(PjrtDeviceDescriptionAttributesArgs, attributes)
                + size_of::<*const PjrtNamedValue>(),
            extension_start: ptr::null_mut(),
            device_description: desc,
            num_attributes: 0,
            attributes: ptr::null(),
        };
        unsafe {
            self.call_status(
                SLOT_DEVICE_DESCRIPTION_ATTRIBUTES,
                "PJRT_DeviceDescription_Attributes",
                &mut args,
            )?
        };
        decode_named_values(args.attributes, args.num_attributes)
    }

    pub(crate) fn compile_mlir(
        &self,
        client: *mut c_void,
        device_id: i32,
        mlir: &str,
    ) -> Result<*mut c_void> {
        let mut code = mlir.as_bytes().to_vec();
        let format = b"mlir";
        let compile_options = single_device_compile_options(device_id)?;
        let program = PjrtProgram {
            struct_size: offset_of!(PjrtProgram, format_size) + size_of::<usize>(),
            extension_start: ptr::null_mut(),
            code: code.as_mut_ptr() as *mut c_char,
            code_size: code.len(),
            format: format.as_ptr() as *const c_char,
            format_size: format.len(),
        };
        let mut args = client_compile_args(client, &program, &compile_options);
        unsafe { self.call_status(SLOT_CLIENT_COMPILE, "PJRT_Client_Compile", &mut args)? };
        ensure!(
            !args.executable.is_null(),
            "PJRT_Client_Compile returned null executable"
        );
        Ok(args.executable)
    }

    pub(crate) fn destroy_loaded_executable(&self, executable: *mut c_void) {
        if executable.is_null() {
            return;
        }
        let mut args = PjrtExecutableDestroyArgs {
            struct_size: offset_of!(PjrtExecutableDestroyArgs, executable)
                + size_of::<*mut c_void>(),
            extension_start: ptr::null_mut(),
            executable,
        };
        let _ = unsafe {
            self.call_status(
                SLOT_LOADED_EXECUTABLE_DESTROY,
                "PJRT_LoadedExecutable_Destroy",
                &mut args,
            )
        };
    }

    pub(crate) fn loaded_executable_metadata(
        &self,
        loaded: *mut c_void,
    ) -> Result<(usize, CompiledMemoryStats)> {
        let mut get_args = PjrtLoadedExecutableGetExecutableArgs {
            struct_size: offset_of!(PjrtLoadedExecutableGetExecutableArgs, executable)
                + size_of::<*mut c_void>(),
            extension_start: ptr::null_mut(),
            loaded_executable: loaded,
            executable: ptr::null_mut(),
        };
        unsafe {
            self.call_status(
                SLOT_LOADED_EXECUTABLE_GET_EXECUTABLE,
                "PJRT_LoadedExecutable_GetExecutable",
                &mut get_args,
            )?
        };
        ensure!(
            !get_args.executable.is_null(),
            "PJRT_LoadedExecutable_GetExecutable returned null"
        );
        let exec = get_args.executable;
        let num_outputs = self.executable_num_outputs(exec);
        let stats = self.executable_compiled_memory_stats(exec);
        self.destroy_executable(exec);
        Ok((num_outputs?, stats?))
    }

    pub(crate) fn serialize_loaded_executable(&self, loaded: *mut c_void) -> Result<Vec<u8>> {
        let mut get_args = PjrtLoadedExecutableGetExecutableArgs {
            struct_size: offset_of!(PjrtLoadedExecutableGetExecutableArgs, executable)
                + size_of::<*mut c_void>(),
            extension_start: ptr::null_mut(),
            loaded_executable: loaded,
            executable: ptr::null_mut(),
        };
        unsafe {
            self.call_status(
                SLOT_LOADED_EXECUTABLE_GET_EXECUTABLE,
                "PJRT_LoadedExecutable_GetExecutable",
                &mut get_args,
            )?
        };
        ensure!(
            !get_args.executable.is_null(),
            "PJRT_LoadedExecutable_GetExecutable returned null"
        );
        struct ExecGuard<'a> {
            api: &'a PjrtApi,
            exec: *mut c_void,
        }
        impl Drop for ExecGuard<'_> {
            fn drop(&mut self) {
                self.api.destroy_executable(self.exec);
            }
        }
        let exec_guard = ExecGuard {
            api: self,
            exec: get_args.executable,
        };
        let mut ser_args = PjrtExecutableSerializeArgs {
            struct_size: offset_of!(PjrtExecutableSerializeArgs, serialized_executable_deleter)
                + size_of::<Option<unsafe extern "C" fn(*mut c_void)>>(),
            extension_start: ptr::null_mut(),
            executable: exec_guard.exec.cast_const(),
            serialized_bytes: ptr::null(),
            serialized_bytes_size: 0,
            serialized_executable: ptr::null_mut(),
            serialized_executable_deleter: None,
        };
        let serialize_res = unsafe {
            self.call_status(
                SLOT_EXECUTABLE_SERIALIZE,
                "PJRT_Executable_Serialize",
                &mut ser_args,
            )
        };
        struct SerializedGuard {
            handle: *mut c_void,
            deleter: Option<unsafe extern "C" fn(*mut c_void)>,
        }
        impl Drop for SerializedGuard {
            fn drop(&mut self) {
                if !self.handle.is_null()
                    && let Some(deleter) = self.deleter
                {
                    unsafe { deleter(self.handle) };
                }
            }
        }
        let _ser_guard = SerializedGuard {
            handle: ser_args.serialized_executable,
            deleter: ser_args.serialized_executable_deleter,
        };
        serialize_res?;
        ensure!(
            ser_args.serialized_bytes_size > 0,
            "PJRT_Executable_Serialize returned empty serialized payload"
        );
        // SAFETY: `serialized_bytes` is valid for `serialized_bytes_size` bytes until `_ser_guard` drops.
        let bytes = unsafe {
            checked_raw_slice(
                ser_args.serialized_bytes.cast::<u8>(),
                ser_args.serialized_bytes_size,
                "PJRT_Executable_Serialize",
            )?
        };
        Ok(bytes.to_vec())
    }

    pub(crate) fn deserialize_and_load_executable(
        &self,
        client: *mut c_void,
        serialized: &[u8],
    ) -> Result<*mut c_void> {
        ensure!(
            !serialized.is_empty(),
            "PJRT_Executable_DeserializeAndLoad serialized payload is empty"
        );
        let mut args = deserialize_and_load_args(client, serialized);
        unsafe {
            self.call_status(
                SLOT_EXECUTABLE_DESERIALIZE_AND_LOAD,
                "PJRT_Executable_DeserializeAndLoad",
                &mut args,
            )?
        };
        ensure!(
            !args.loaded_executable.is_null(),
            "PJRT_Executable_DeserializeAndLoad returned null executable"
        );
        Ok(args.loaded_executable)
    }

    fn executable_num_outputs(&self, executable: *mut c_void) -> Result<usize> {
        let mut args = PjrtExecutableNumOutputsArgs {
            struct_size: offset_of!(PjrtExecutableNumOutputsArgs, num_outputs) + size_of::<usize>(),
            extension_start: ptr::null_mut(),
            executable,
            num_outputs: 0,
        };
        unsafe {
            self.call_status(
                SLOT_EXECUTABLE_NUM_OUTPUTS,
                "PJRT_Executable_NumOutputs",
                &mut args,
            )?
        };
        Ok(args.num_outputs)
    }

    fn executable_compiled_memory_stats(
        &self,
        executable: *mut c_void,
    ) -> Result<CompiledMemoryStats> {
        let mut args = PjrtExecutableCompiledMemoryStatsArgs {
            struct_size: offset_of!(
                PjrtExecutableCompiledMemoryStatsArgs,
                peak_unpadded_heap_bytes
            ) + size_of::<i64>(),
            extension_start: ptr::null_mut(),
            executable,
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
            peak_memory_in_bytes: 0,
            total_size_in_bytes: 0,
            total_allocation_bytes: 0,
            indefinite_allocations: 0,
            peak_unpadded_heap_bytes: 0,
        };
        unsafe {
            self.call_status(
                SLOT_EXECUTABLE_GET_COMPILED_MEMORY_STATS,
                "PJRT_Executable_GetCompiledMemoryStats",
                &mut args,
            )?
        };
        Ok(CompiledMemoryStats {
            generated_code_size_in_bytes: args.generated_code_size_in_bytes,
            argument_size_in_bytes: args.argument_size_in_bytes,
            output_size_in_bytes: args.output_size_in_bytes,
            alias_size_in_bytes: args.alias_size_in_bytes,
            temp_size_in_bytes: args.temp_size_in_bytes,
            host_generated_code_size_in_bytes: args.host_generated_code_size_in_bytes,
            host_argument_size_in_bytes: args.host_argument_size_in_bytes,
            host_output_size_in_bytes: args.host_output_size_in_bytes,
            host_alias_size_in_bytes: args.host_alias_size_in_bytes,
            host_temp_size_in_bytes: args.host_temp_size_in_bytes,
            peak_memory_in_bytes: args.peak_memory_in_bytes,
            total_size_in_bytes: args.total_size_in_bytes,
            total_allocation_bytes: args.total_allocation_bytes,
            indefinite_allocations: args.indefinite_allocations,
            peak_unpadded_heap_bytes: args.peak_unpadded_heap_bytes,
        })
    }

    fn destroy_executable(&self, executable: *mut c_void) {
        if executable.is_null() {
            return;
        }
        let mut args = PjrtExecutableDestroyArgs {
            struct_size: offset_of!(PjrtExecutableDestroyArgs, executable)
                + size_of::<*mut c_void>(),
            extension_start: ptr::null_mut(),
            executable,
        };
        let _ = unsafe {
            self.call_status(
                SLOT_EXECUTABLE_DESTROY,
                "PJRT_Executable_Destroy",
                &mut args,
            )
        };
    }

    pub(crate) fn execute_single_device_async(
        &self,
        executable: *mut c_void,
        execute_device: *mut c_void,
        inputs: &[*mut c_void],
        non_donatable_input_indices: &[i64],
        num_outputs: usize,
    ) -> Result<(Vec<*mut c_void>, *mut c_void)> {
        let mut options = execute_options_with_non_donatable(non_donatable_input_indices);
        let arg_list_ptr = inputs.as_ptr();
        let arg_lists = [arg_list_ptr];
        let mut out_storage = vec![ptr::null_mut(); num_outputs];
        let out_lists = [out_storage.as_mut_ptr()];
        let mut complete_event: *mut c_void = ptr::null_mut();
        for (idx, &input) in inputs.iter().enumerate() {
            ensure!(
                !input.is_null(),
                "PJRT_LoadedExecutable_Execute input[{idx}] is null"
            );
        }
        let arg_lists = if inputs.is_empty() {
            [ptr::null()]
        } else {
            arg_lists
        };
        let out_lists = if num_outputs == 0 {
            [ptr::null_mut()]
        } else {
            out_lists
        };

        let mut args = single_device_execute_args(
            (executable, execute_device),
            &mut options,
            (arg_lists.as_ptr(), inputs.len()),
            out_lists.as_ptr(),
            &mut complete_event,
        )?;
        if let Err(err) = unsafe {
            self.call_status(
                SLOT_LOADED_EXECUTABLE_EXECUTE,
                "PJRT_LoadedExecutable_Execute",
                &mut args,
            )
        } {
            let _ = self.await_and_destroy_event(
                complete_event,
                "PJRT_LoadedExecutable_Execute error cleanup",
            );
            for &out in &out_storage {
                self.destroy_buffer(out);
            }
            return Err(err);
        }
        for (idx, &buf) in out_storage.iter().enumerate() {
            if buf.is_null() {
                let _ = self.await_and_destroy_event(
                    complete_event,
                    "PJRT_LoadedExecutable_Execute cleanup",
                );
                for &out in &out_storage {
                    self.destroy_buffer(out);
                }
                bail!("PJRT_LoadedExecutable_Execute output[{idx}] is null");
            }
        }
        Ok((out_storage, complete_event))
    }

    pub(crate) unsafe fn buffer_from_host_buffer_async(
        &self,
        client: *mut c_void,
        spec: HostBufferSpec<'_>,
    ) -> Result<(*mut c_void, *mut c_void)> {
        ensure!(
            !client.is_null(),
            "PJRT_Client_BufferFromHostBuffer client is null"
        );
        ensure!(
            spec.device.is_null() != spec.memory.is_null(),
            "PJRT_Client_BufferFromHostBuffer requires exactly one of device or memory"
        );
        let mut elems = 1usize;
        for &dim in spec.dims {
            ensure!(
                dim >= 0,
                "PJRT_Client_BufferFromHostBuffer negative dim {dim}"
            );
            elems = elems
                .checked_mul(usize::try_from(dim).context("BufferFromHostBuffer dim overflow")?)
                .context("BufferFromHostBuffer element count overflow")?;
        }
        ensure!(
            elems == 0 || !spec.data.is_null(),
            "PJRT_Client_BufferFromHostBuffer data is null for non-empty buffer"
        );
        let dims_ptr = if spec.dims.is_empty() {
            ptr::null()
        } else {
            spec.dims.as_ptr()
        };
        let mut args = PjrtBufferFromHostBufferArgs {
            struct_size: offset_of!(PjrtBufferFromHostBufferArgs, buffer)
                + size_of::<*mut c_void>(),
            extension_start: ptr::null_mut(),
            client,
            data: spec.data,
            buffer_type: spec.buffer_type as c_int,
            dims: dims_ptr,
            num_dims: spec.dims.len(),
            byte_strides: ptr::null(),
            num_byte_strides: 0,
            host_buffer_semantics: spec.semantics as c_int,
            device: spec.device,
            memory: spec.memory,
            device_layout: ptr::null_mut(),
            done_with_host_buffer: ptr::null_mut(),
            buffer: ptr::null_mut(),
        };
        if let Err(err) = unsafe {
            self.call_status(
                SLOT_CLIENT_BUFFER_FROM_HOST_BUFFER,
                "PJRT_Client_BufferFromHostBuffer",
                &mut args,
            )
        } {
            let _ = self.await_and_destroy_event(
                args.done_with_host_buffer,
                "BufferFromHostBuffer.done_with_host_buffer error cleanup",
            );
            self.destroy_buffer(args.buffer);
            return Err(err);
        }
        if args.buffer.is_null() {
            let _ = self.await_and_destroy_event(
                args.done_with_host_buffer,
                "BufferFromHostBuffer.done_with_host_buffer cleanup",
            );
            bail!("PJRT_Client_BufferFromHostBuffer returned null buffer");
        }
        Ok((args.buffer, args.done_with_host_buffer))
    }

    pub(crate) unsafe fn buffer_from_host_buffer(
        &self,
        client: *mut c_void,
        spec: HostBufferSpec<'_>,
    ) -> Result<*mut c_void> {
        let (buffer, done_event) = unsafe { self.buffer_from_host_buffer_async(client, spec)? };
        if let Err(err) =
            self.await_and_destroy_event(done_event, "BufferFromHostBuffer.done_with_host_buffer")
        {
            self.destroy_buffer(buffer);
            return Err(err);
        }
        Ok(buffer)
    }

    pub(crate) fn await_buffer_ready(&self, buffer: *mut c_void) -> Result<()> {
        let mut args = PjrtBufferReadyEventArgs {
            struct_size: offset_of!(PjrtBufferReadyEventArgs, event) + size_of::<*mut c_void>(),
            extension_start: ptr::null_mut(),
            buffer,
            event: ptr::null_mut(),
        };
        unsafe { self.call_status(SLOT_BUFFER_READY_EVENT, "PJRT_Buffer_ReadyEvent", &mut args)? };
        self.await_and_destroy_event(args.event, "PJRT_Buffer_ReadyEvent")
    }

    pub(crate) fn buffer_on_device_size(&self, buffer: *mut c_void) -> Result<usize> {
        let mut args = PjrtBufferOnDeviceSizeArgs {
            struct_size: offset_of!(PjrtBufferOnDeviceSizeArgs, on_device_size_in_bytes)
                + size_of::<usize>(),
            extension_start: ptr::null_mut(),
            buffer,
            on_device_size_in_bytes: 0,
        };
        unsafe {
            self.call_status(
                SLOT_BUFFER_ON_DEVICE_SIZE_IN_BYTES,
                "PJRT_Buffer_OnDeviceSizeInBytes",
                &mut args,
            )?
        };
        Ok(args.on_device_size_in_bytes)
    }

    fn buffer_rank(&self, buffer: *mut c_void) -> Result<usize> {
        ensure!(!buffer.is_null(), "PJRT_Buffer_Dimensions buffer is null");
        let mut args = PjrtBufferDimensionsArgs {
            struct_size: offset_of!(PjrtBufferDimensionsArgs, num_dims) + size_of::<usize>(),
            extension_start: ptr::null_mut(),
            buffer,
            dims: ptr::null(),
            num_dims: 0,
        };
        unsafe { self.call_status(SLOT_BUFFER_DIMENSIONS, "PJRT_Buffer_Dimensions", &mut args)? };
        Ok(args.num_dims)
    }

    /// Copies a device buffer to `dst` in explicit C row-major (`[rank-1, ..., 0]`) host layout.
    pub(crate) fn buffer_to_host(&self, buffer: *mut c_void, dst: &mut [u8]) -> Result<()> {
        let rank = self.buffer_rank(buffer)?;
        let mut stack_order = [0i64; 8];
        let heap_order: Option<Vec<i64>>;
        let minor_to_major: &[i64] = if rank <= stack_order.len() {
            for (i, slot) in stack_order.iter_mut().take(rank).enumerate() {
                *slot = (rank - 1 - i) as i64;
            }
            heap_order = None;
            &stack_order[..rank]
        } else {
            heap_order = Some(row_major_minor_to_major(rank));
            heap_order.as_deref().unwrap_or(&[])
        };
        let mut host_layout = PjrtBufferMemoryLayout {
            struct_size: offset_of!(PjrtBufferMemoryLayout, layout_type) + size_of::<c_int>(),
            extension_start: ptr::null_mut(),
            tiled: PjrtBufferMemoryLayoutTiled {
                struct_size: offset_of!(PjrtBufferMemoryLayoutTiled, num_tiles)
                    + size_of::<usize>(),
                extension_start: ptr::null_mut(),
                minor_to_major: minor_to_major.as_ptr(),
                minor_to_major_size: minor_to_major.len(),
                tile_dims: ptr::null(),
                tile_dim_sizes: ptr::null(),
                num_tiles: 0,
            },
            layout_type: PJRT_BUFFER_MEMORY_LAYOUT_TYPE_TILED,
        };
        let host_layout_ptr = if minor_to_major.is_empty() {
            ptr::null_mut()
        } else {
            &mut host_layout as *mut PjrtBufferMemoryLayout
        };
        let mut query = PjrtBufferToHostArgs {
            struct_size: offset_of!(PjrtBufferToHostArgs, event) + size_of::<*mut c_void>(),
            extension_start: ptr::null_mut(),
            src: buffer,
            host_layout: host_layout_ptr,
            dst: ptr::null_mut(),
            dst_size: 0,
            event: ptr::null_mut(),
        };
        unsafe {
            self.call_status(
                SLOT_BUFFER_TO_HOST_BUFFER,
                "PJRT_Buffer_ToHostBuffer(size)",
                &mut query,
            )?
        };
        ensure!(
            dst.len() == query.dst_size,
            "PJRT_Buffer_ToHostBuffer dst len {} != required {}",
            dst.len(),
            query.dst_size
        );
        // Non-null stack placeholder avoids dangling 0x1 on 0-byte buffers and preserves PJRT error checks.
        let mut empty_placeholder = 0u8;
        let dst_ptr = if dst.is_empty() {
            (&mut empty_placeholder as *mut u8).cast::<c_void>()
        } else {
            dst.as_mut_ptr().cast::<c_void>()
        };
        let mut args = PjrtBufferToHostArgs {
            struct_size: offset_of!(PjrtBufferToHostArgs, event) + size_of::<*mut c_void>(),
            extension_start: ptr::null_mut(),
            src: buffer,
            host_layout: host_layout_ptr,
            dst: dst_ptr,
            dst_size: dst.len(),
            event: ptr::null_mut(),
        };
        let status = unsafe {
            self.call_status(
                SLOT_BUFFER_TO_HOST_BUFFER,
                "PJRT_Buffer_ToHostBuffer",
                &mut args,
            )
        };
        let res = match status {
            Ok(()) => self.await_and_destroy_event(args.event, "PJRT_Buffer_ToHostBuffer"),
            Err(err) => {
                let _ = self
                    .await_and_destroy_event(args.event, "PJRT_Buffer_ToHostBuffer error cleanup");
                Err(err)
            }
        };
        drop((host_layout, heap_order));
        res
    }

    pub(crate) fn buffer_copy_to_memory(
        &self,
        buffer: *mut c_void,
        dst_memory: *mut c_void,
    ) -> Result<*mut c_void> {
        let dst = self.buffer_copy_to_memory_async(buffer, dst_memory)?;
        if let Err(err) = self.await_buffer_ready(dst) {
            self.destroy_buffer(dst);
            return Err(err);
        }
        Ok(dst)
    }

    pub(crate) fn buffer_copy_to_memory_async(
        &self,
        buffer: *mut c_void,
        dst_memory: *mut c_void,
    ) -> Result<*mut c_void> {
        let mut args = PjrtBufferCopyToMemoryArgs {
            struct_size: offset_of!(PjrtBufferCopyToMemoryArgs, dst_buffer)
                + size_of::<*mut c_void>(),
            extension_start: ptr::null_mut(),
            buffer,
            dst_memory,
            dst_buffer: ptr::null_mut(),
        };
        unsafe {
            self.call_status(
                SLOT_BUFFER_COPY_TO_MEMORY,
                "PJRT_Buffer_CopyToMemory",
                &mut args,
            )?
        };
        ensure!(
            !args.dst_buffer.is_null(),
            "PJRT_Buffer_CopyToMemory returned null buffer"
        );
        Ok(args.dst_buffer)
    }

    pub(crate) fn destroy_buffer(&self, buffer: *mut c_void) {
        if buffer.is_null() {
            return;
        }
        let mut args = PjrtBufferDestroyArgs {
            struct_size: offset_of!(PjrtBufferDestroyArgs, buffer) + size_of::<*mut c_void>(),
            extension_start: ptr::null_mut(),
            buffer,
        };
        let _ = unsafe { self.call_status(SLOT_BUFFER_DESTROY, "PJRT_Buffer_Destroy", &mut args) };
    }

    pub(crate) unsafe fn dma_map(
        &self,
        client: *mut c_void,
        data: *mut c_void,
        size: usize,
    ) -> Result<()> {
        ensure!(!client.is_null(), "PJRT_Client_DmaMap client is null");
        ensure!(!data.is_null(), "PJRT_Client_DmaMap data is null");
        ensure!(size > 0, "PJRT_Client_DmaMap size must be non-zero");
        let mut args = PjrtClientDmaMapArgs {
            struct_size: offset_of!(PjrtClientDmaMapArgs, size) + size_of::<usize>(),
            extension_start: ptr::null_mut(),
            client,
            data,
            size,
        };
        unsafe { self.call_status(SLOT_CLIENT_DMA_MAP, "PJRT_Client_DmaMap", &mut args) }
    }

    pub(crate) unsafe fn dma_unmap(&self, client: *mut c_void, data: *mut c_void) -> Result<()> {
        ensure!(!client.is_null(), "PJRT_Client_DmaUnmap client is null");
        ensure!(!data.is_null(), "PJRT_Client_DmaUnmap data is null");
        let mut args = PjrtClientDmaUnmapArgs {
            struct_size: offset_of!(PjrtClientDmaUnmapArgs, data) + size_of::<*mut c_void>(),
            extension_start: ptr::null_mut(),
            client,
            data,
        };
        unsafe { self.call_status(SLOT_CLIENT_DMA_UNMAP, "PJRT_Client_DmaUnmap", &mut args) }
    }
}

#[cfg(test)]
mod tests;
