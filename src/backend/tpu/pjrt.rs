//! Minimal FFI bindings to the official OpenXLA PJRT C API (`xla/pjrt/c/pjrt_c_api.h`).

use anyhow::{Context, Result, bail, ensure};
use std::{
    collections::BTreeMap,
    ffi::{CStr, CString, c_char, c_int, c_void},
    mem::{offset_of, size_of},
    path::Path,
    ptr, slice,
    sync::{Arc, Mutex},
};

pub(crate) const PJRT_API_MAJOR_EXPECTED: c_int = 0;

const SLOT_ERROR_DESTROY: usize = 3;
const SLOT_ERROR_MESSAGE: usize = 4;
const SLOT_ERROR_GET_CODE: usize = 5;
const SLOT_PLUGIN_INITIALIZE: usize = 6;
const SLOT_PLUGIN_ATTRIBUTES: usize = 7;
const SLOT_EVENT_DESTROY: usize = 8;
const SLOT_EVENT_AWAIT: usize = 11;
const SLOT_CLIENT_CREATE: usize = 13;
const SLOT_CLIENT_DESTROY: usize = 14;
const SLOT_CLIENT_PLATFORM_NAME: usize = 15;
const SLOT_CLIENT_PLATFORM_VERSION: usize = 17;
const SLOT_CLIENT_DEVICES: usize = 18;
const SLOT_CLIENT_ADDRESSABLE_DEVICES: usize = 19;
const SLOT_CLIENT_COMPILE: usize = 23;
const SLOT_CLIENT_BUFFER_FROM_HOST_BUFFER: usize = 25;
const SLOT_DEVICE_DESCRIPTION_ID: usize = 26;
const SLOT_DEVICE_DESCRIPTION_ATTRIBUTES: usize = 28;
const SLOT_DEVICE_DESCRIPTION_KIND: usize = 29;
const SLOT_DEVICE_DESCRIPTION_DEBUG_STRING: usize = 30;
const SLOT_DEVICE_GET_DESCRIPTION: usize = 32;
const SLOT_DEVICE_LOCAL_HARDWARE_ID: usize = 34;
const SLOT_DEVICE_ADDRESSABLE_MEMORIES: usize = 35;
const SLOT_DEVICE_DEFAULT_MEMORY: usize = 36;
const SLOT_DEVICE_MEMORY_STATS: usize = 37;
const SLOT_MEMORY_KIND: usize = 39;
const SLOT_EXECUTABLE_DESTROY: usize = 43;
const SLOT_EXECUTABLE_NUM_OUTPUTS: usize = 47;
const SLOT_EXECUTABLE_SERIALIZE: usize = 52;
const SLOT_LOADED_EXECUTABLE_DESTROY: usize = 53;
const SLOT_LOADED_EXECUTABLE_GET_EXECUTABLE: usize = 54;
const SLOT_LOADED_EXECUTABLE_EXECUTE: usize = 58;
const SLOT_EXECUTABLE_DESERIALIZE_AND_LOAD: usize = 59;
const SLOT_BUFFER_DESTROY: usize = 61;
const SLOT_BUFFER_DIMENSIONS: usize = 63;
const SLOT_BUFFER_ON_DEVICE_SIZE_IN_BYTES: usize = 67;
const SLOT_BUFFER_TO_HOST_BUFFER: usize = 73;
const SLOT_BUFFER_READY_EVENT: usize = 75;
const SLOT_BUFFER_COPY_TO_MEMORY: usize = 95;
const SLOT_EXECUTABLE_GET_COMPILED_MEMORY_STATS: usize = 99;
const SLOT_CLIENT_DMA_MAP: usize = 113;
const SLOT_CLIENT_DMA_UNMAP: usize = 114;
const PJRT_BUFFER_MEMORY_LAYOUT_TYPE_TILED: c_int = 0;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct PjrtApiVersion {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub major_version: c_int,
    pub minor_version: c_int,
}

#[repr(C)]
struct PjrtApiHeader {
    struct_size: usize,
    extension_start: *mut c_void,
    version: PjrtApiVersion,
}

#[repr(C)]
#[derive(Clone, Copy)]
union PjrtNamedValueUnion {
    string_value: *const c_char,
    int64_value: i64,
    int64_array_value: *const i64,
    float_value: f32,
    bool_value: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PjrtNamedValue {
    struct_size: usize,
    extension_start: *mut c_void,
    name: *const c_char,
    name_size: usize,
    value_type: c_int,
    value: PjrtNamedValueUnion,
    value_size: usize,
}

#[repr(C)]
struct PjrtErrorDestroyArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    error: *mut c_void,
}

#[repr(C)]
struct PjrtErrorMessageArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    error: *const c_void,
    message: *const c_char,
    message_size: usize,
}

#[repr(C)]
struct PjrtErrorGetCodeArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    error: *const c_void,
    code: c_int,
}

#[repr(C)]
struct PjrtPluginInitializeArgs {
    struct_size: usize,
    extension_start: *mut c_void,
}

#[repr(C)]
struct PjrtPluginAttributesArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    attributes: *const PjrtNamedValue,
    num_attributes: usize,
}

#[repr(C)]
struct PjrtEventArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    event: *mut c_void,
}

#[repr(C)]
struct PjrtClientCreateArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    create_options: *const PjrtNamedValue,
    num_options: usize,
    kv_get_callback: *const c_void,
    kv_get_user_arg: *mut c_void,
    kv_put_callback: *const c_void,
    kv_put_user_arg: *mut c_void,
    client: *mut c_void,
    kv_try_get_callback: *const c_void,
    kv_try_get_user_arg: *mut c_void,
}

#[repr(C)]
struct PjrtClientDestroyArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    client: *mut c_void,
}

#[repr(C)]
struct PjrtClientStringArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    client: *mut c_void,
    data: *const c_char,
    size: usize,
}

#[repr(C)]
struct PjrtClientDevicesArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    client: *mut c_void,
    devices: *const *mut c_void,
    num_devices: usize,
}

#[repr(C)]
struct PjrtProgram {
    struct_size: usize,
    extension_start: *mut c_void,
    code: *mut c_char,
    code_size: usize,
    format: *const c_char,
    format_size: usize,
}

#[repr(C)]
struct PjrtClientCompileArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    client: *mut c_void,
    program: *const PjrtProgram,
    compile_options: *const c_char,
    compile_options_size: usize,
    executable: *mut c_void,
}

#[repr(C)]
struct PjrtBufferFromHostBufferArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    client: *mut c_void,
    data: *const c_void,
    buffer_type: c_int,
    dims: *const i64,
    num_dims: usize,
    byte_strides: *const i64,
    num_byte_strides: usize,
    host_buffer_semantics: c_int,
    device: *mut c_void,
    memory: *mut c_void,
    device_layout: *mut c_void,
    done_with_host_buffer: *mut c_void,
    buffer: *mut c_void,
}

#[repr(C)]
struct PjrtClientDmaMapArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    client: *mut c_void,
    data: *mut c_void,
    size: usize,
}

#[repr(C)]
struct PjrtClientDmaUnmapArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    client: *mut c_void,
    data: *mut c_void,
}

#[repr(C)]
struct PjrtDeviceGetDescriptionArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    device: *mut c_void,
    device_description: *mut c_void,
}

#[repr(C)]
struct PjrtDeviceLocalHardwareIdArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    device: *mut c_void,
    local_hardware_id: c_int,
}

#[repr(C)]
struct PjrtDeviceAddressableMemoriesArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    device: *mut c_void,
    memories: *const *mut c_void,
    num_memories: usize,
}

#[repr(C)]
struct PjrtDeviceDefaultMemoryArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    device: *mut c_void,
    memory: *mut c_void,
}

#[repr(C)]
struct PjrtDeviceMemoryStatsArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    device: *mut c_void,
    bytes_in_use: i64,
    peak_bytes_in_use: i64,
    peak_bytes_in_use_is_set: u8,
    num_allocs: i64,
    num_allocs_is_set: u8,
    largest_alloc_size: i64,
    largest_alloc_size_is_set: u8,
    bytes_limit: i64,
    bytes_limit_is_set: u8,
    bytes_reserved: i64,
    bytes_reserved_is_set: u8,
    peak_bytes_reserved: i64,
    peak_bytes_reserved_is_set: u8,
    bytes_reservable_limit: i64,
    bytes_reservable_limit_is_set: u8,
    largest_free_block_bytes: i64,
    largest_free_block_bytes_is_set: u8,
    pool_bytes: i64,
    pool_bytes_is_set: u8,
    peak_pool_bytes: i64,
    peak_pool_bytes_is_set: u8,
    peak_allocated_bytes: i64,
    peak_allocated_bytes_is_set: u8,
}

#[repr(C)]
struct PjrtDeviceDescriptionIdArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    device_description: *mut c_void,
    id: c_int,
}

#[repr(C)]
struct PjrtDeviceDescriptionStringArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    device_description: *mut c_void,
    data: *const c_char,
    size: usize,
}

#[repr(C)]
struct PjrtDeviceDescriptionAttributesArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    device_description: *mut c_void,
    num_attributes: usize,
    attributes: *const PjrtNamedValue,
}

#[repr(C)]
struct PjrtMemoryKindArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    memory: *mut c_void,
    kind: *const c_char,
    kind_size: usize,
}

#[repr(C)]
struct PjrtExecutableDestroyArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    executable: *mut c_void,
}

#[repr(C)]
struct PjrtExecutableNumOutputsArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    executable: *mut c_void,
    num_outputs: usize,
}

#[repr(C)]
struct PjrtExecutableCompiledMemoryStatsArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    executable: *mut c_void,
    generated_code_size_in_bytes: i64,
    argument_size_in_bytes: i64,
    output_size_in_bytes: i64,
    alias_size_in_bytes: i64,
    temp_size_in_bytes: i64,
    host_generated_code_size_in_bytes: i64,
    host_argument_size_in_bytes: i64,
    host_output_size_in_bytes: i64,
    host_alias_size_in_bytes: i64,
    host_temp_size_in_bytes: i64,
    peak_memory_in_bytes: i64,
    total_size_in_bytes: i64,
    total_allocation_bytes: i64,
    indefinite_allocations: i64,
    peak_unpadded_heap_bytes: i64,
}

#[repr(C)]
struct PjrtLoadedExecutableGetExecutableArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    loaded_executable: *mut c_void,
    executable: *mut c_void,
}

#[repr(C)]
struct PjrtExecutableSerializeArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    executable: *const c_void,
    serialized_bytes: *const c_char,
    serialized_bytes_size: usize,
    serialized_executable: *mut c_void,
    serialized_executable_deleter: Option<unsafe extern "C" fn(*mut c_void)>,
}

#[repr(C)]
struct PjrtExecutableDeserializeAndLoadArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    client: *mut c_void,
    serialized_executable: *const c_char,
    serialized_executable_size: usize,
    loaded_executable: *mut c_void,
    overridden_serialized_compile_options: *const c_char,
    overridden_serialized_compile_options_size: usize,
    load_options: *mut c_void,
}

#[repr(C)]
struct PjrtExecuteOptions {
    struct_size: usize,
    extension_start: *mut c_void,
    send_callbacks: *mut *mut c_void,
    recv_callbacks: *mut *mut c_void,
    num_send_ops: usize,
    num_recv_ops: usize,
    launch_id: c_int,
    non_donatable_input_indices: *const i64,
    num_non_donatable_input_indices: usize,
    context: *mut c_void,
    call_location: *const c_char,
    num_tasks: usize,
    task_ids: *mut c_int,
    incarnation_ids: *mut i64,
    multi_slice_config: *mut c_void,
    use_major_to_minor_data_layout_for_callbacks: bool,
    hlo_output_callbacks: *mut c_void,
    num_hlo_output_callbacks: usize,
    custom_options: *const PjrtNamedValue,
    num_custom_options: usize,
}

#[repr(C)]
struct PjrtLoadedExecutableExecuteArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    executable: *mut c_void,
    options: *mut PjrtExecuteOptions,
    argument_lists: *const *const *mut c_void,
    num_devices: usize,
    num_args: usize,
    output_lists: *const *mut *mut c_void,
    device_complete_events: *mut *mut c_void,
    execute_device: *mut c_void,
}

#[repr(C)]
struct PjrtBufferDestroyArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    buffer: *mut c_void,
}

#[repr(C)]
struct PjrtBufferOnDeviceSizeArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    buffer: *mut c_void,
    on_device_size_in_bytes: usize,
}

#[repr(C)]
struct PjrtBufferDimensionsArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    buffer: *mut c_void,
    dims: *const i64,
    num_dims: usize,
}

#[repr(C)]
struct PjrtBufferMemoryLayoutTiled {
    struct_size: usize,
    extension_start: *mut c_void,
    minor_to_major: *const i64,
    minor_to_major_size: usize,
    tile_dims: *const i64,
    tile_dim_sizes: *const usize,
    num_tiles: usize,
}

// `PJRT_Buffer_MemoryLayout` holds a C union of `tiled` (56 B, align 8) and `strides` (32 B, align 8),
// so embedding `tiled` directly has identical size, alignment, and `layout_type` offset (72).
#[repr(C)]
struct PjrtBufferMemoryLayout {
    struct_size: usize,
    extension_start: *mut c_void,
    tiled: PjrtBufferMemoryLayoutTiled,
    layout_type: c_int,
}

#[repr(C)]
struct PjrtBufferToHostArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    src: *mut c_void,
    host_layout: *mut PjrtBufferMemoryLayout,
    dst: *mut c_void,
    dst_size: usize,
    event: *mut c_void,
}

#[repr(C)]
struct PjrtBufferReadyEventArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    buffer: *mut c_void,
    event: *mut c_void,
}

#[repr(C)]
struct PjrtBufferCopyToMemoryArgs {
    struct_size: usize,
    extension_start: *mut c_void,
    buffer: *mut c_void,
    dst_memory: *mut c_void,
    dst_buffer: *mut c_void,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum BufferType {
    S32 = 4,
    U8 = 6,
    F32 = 11,
    Bf16 = 13,
}

impl BufferType {
    pub const fn byte_width(self) -> usize {
        match self {
            Self::U8 => 1,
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
        unsafe {
            self.call_status(
                SLOT_EXECUTABLE_SERIALIZE,
                "PJRT_Executable_Serialize",
                &mut ser_args,
            )?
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
        ensure!(
            !ser_args.serialized_bytes.is_null() && ser_args.serialized_bytes_size > 0,
            "PJRT_Executable_Serialize returned empty serialized payload"
        );
        // SAFETY: `serialized_bytes` is valid for `serialized_bytes_size` bytes until `_ser_guard` drops.
        let bytes = unsafe {
            slice::from_raw_parts(
                ser_args.serialized_bytes.cast::<u8>(),
                ser_args.serialized_bytes_size,
            )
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

    pub(crate) fn buffer_dimensions(&self, buffer: *mut c_void) -> Result<Vec<i64>> {
        ensure!(!buffer.is_null(), "PJRT_Buffer_Dimensions buffer is null");
        let mut args = PjrtBufferDimensionsArgs {
            struct_size: offset_of!(PjrtBufferDimensionsArgs, num_dims) + size_of::<usize>(),
            extension_start: ptr::null_mut(),
            buffer,
            dims: ptr::null(),
            num_dims: 0,
        };
        unsafe { self.call_status(SLOT_BUFFER_DIMENSIONS, "PJRT_Buffer_Dimensions", &mut args)? };
        // SAFETY: `args.dims` points to `args.num_dims` `i64` elements valid for `buffer`'s lifetime.
        let slice =
            unsafe { checked_raw_slice(args.dims, args.num_dims, "PJRT_Buffer_Dimensions")? };
        Ok(slice.to_vec())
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

fn dlerror_string() -> String {
    // SAFETY: `dlerror` returns null or a static/thread-local C string.
    let ptr = unsafe { libc::dlerror() };
    if ptr.is_null() {
        "unknown dlerror".into()
    } else {
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }
}

unsafe fn checked_raw_slice<'a, T>(ptr: *const T, len: usize, context: &str) -> Result<&'a [T]> {
    if len == 0 {
        return Ok(&[]);
    }
    ensure!(
        !ptr.is_null(),
        "{context} returned null pointer with len={len}"
    );
    ensure!(ptr.is_aligned(), "{context} returned unaligned pointer");
    let max_elems = isize::MAX as usize / size_of::<T>().max(1);
    ensure!(len <= max_elems, "{context} len={len} exceeds isize::MAX");
    Ok(unsafe { slice::from_raw_parts(ptr, len) })
}

fn bytes_to_string(ptr: *const c_char, len: usize) -> String {
    if ptr.is_null() || len == 0 || len > isize::MAX as usize {
        return String::new();
    }
    let bytes = unsafe { slice::from_raw_parts(ptr as *const u8, len) };
    String::from_utf8_lossy(bytes).into_owned()
}

fn checked_bytes_to_string(ptr: *const c_char, len: usize, context: &str) -> Result<String> {
    let bytes = unsafe { checked_raw_slice(ptr.cast::<u8>(), len, context)? };
    Ok(String::from_utf8_lossy(bytes).into_owned())
}

fn decode_named_values(
    ptr: *const PjrtNamedValue,
    count: usize,
) -> Result<BTreeMap<String, AttrValue>> {
    let mut out = BTreeMap::new();
    let values = unsafe { checked_raw_slice(ptr, count, "PJRT_NamedValue slice")? };
    for item in values {
        let key = checked_bytes_to_string(item.name, item.name_size, "PJRT_NamedValue.name")?;
        let val = match item.value_type {
            0 => AttrValue::String(checked_bytes_to_string(
                unsafe { item.value.string_value },
                item.value_size,
                "PJRT_NamedValue.string_value",
            )?),
            1 => AttrValue::Int64(unsafe { item.value.int64_value }),
            2 => {
                let list = unsafe {
                    checked_raw_slice(
                        item.value.int64_array_value,
                        item.value_size,
                        "PJRT_NamedValue.int64_array_value",
                    )?
                }
                .to_vec();
                AttrValue::Int64List(list)
            }
            3 => AttrValue::Float(unsafe { item.value.float_value }),
            4 => AttrValue::Bool(unsafe { item.value.bool_value } != 0),
            other => AttrValue::String(format!("<unknown PJRT_NamedValue_Type={other}>")),
        };
        out.insert(key, val);
    }
    Ok(out)
}

/// Minor-to-major physical dimension order for C row-major storage (`[rank-1, ..., 0]`).
fn row_major_minor_to_major(rank: usize) -> Vec<i64> {
    (0..rank as i64).rev().collect()
}

fn push_varint_u64(buf: &mut Vec<u8>, mut value: u64) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            buf.push(byte);
            break;
        }
        buf.push(byte | 0x80);
    }
}

/// Proto3 wire encoding of `xla::CompileOptionsProto` for a 1-replica, 1-partition
/// executable assigned to `device_id` (`xla/pjrt/proto/compile_options.proto`, `xla/xla_data.proto`).
pub(crate) fn single_device_compile_options(device_id: i32) -> Result<Vec<u8>> {
    ensure!(
        device_id >= 0,
        "TPU compile device_id must be non-negative, got {device_id}"
    );
    let mut id_varint = Vec::with_capacity(5);
    push_varint_u64(&mut id_varint, device_id as u64);

    let mut comp_dev = Vec::with_capacity(2 + id_varint.len());
    comp_dev.push(0x0a);
    push_varint_u64(&mut comp_dev, id_varint.len() as u64);
    comp_dev.extend_from_slice(&id_varint);

    let mut dev_assign = Vec::with_capacity(6 + comp_dev.len());
    dev_assign.extend_from_slice(&[0x08, 0x01, 0x10, 0x01, 0x1a]);
    push_varint_u64(&mut dev_assign, comp_dev.len() as u64);
    dev_assign.extend_from_slice(&comp_dev);

    // `device_ordinal = -1` leaves StreamExecutor ordinal unset in ExecutableBuildOptionsFromProto.
    let mut build_opts = Vec::with_capacity(17 + dev_assign.len());
    build_opts.push(0x08);
    push_varint_u64(&mut build_opts, (-1i64) as u64);
    build_opts.extend_from_slice(&[0x20, 0x01, 0x28, 0x01, 0x4a]);
    push_varint_u64(&mut build_opts, dev_assign.len() as u64);
    build_opts.extend_from_slice(&dev_assign);

    let mut out = Vec::with_capacity(2 + build_opts.len());
    out.push(0x1a);
    push_varint_u64(&mut out, build_opts.len() as u64);
    out.extend_from_slice(&build_opts);
    Ok(out)
}

fn client_compile_args(
    client: *mut c_void,
    program: *const PjrtProgram,
    compile_options: &[u8],
) -> PjrtClientCompileArgs {
    PjrtClientCompileArgs {
        struct_size: offset_of!(PjrtClientCompileArgs, executable) + size_of::<*mut c_void>(),
        extension_start: ptr::null_mut(),
        client,
        program,
        compile_options: compile_options.as_ptr() as *const c_char,
        compile_options_size: compile_options.len(),
        executable: ptr::null_mut(),
    }
}

fn deserialize_and_load_args(
    client: *mut c_void,
    serialized: &[u8],
) -> PjrtExecutableDeserializeAndLoadArgs {
    PjrtExecutableDeserializeAndLoadArgs {
        struct_size: offset_of!(PjrtExecutableDeserializeAndLoadArgs, loaded_executable)
            + size_of::<*mut c_void>(),
        extension_start: ptr::null_mut(),
        client,
        serialized_executable: serialized.as_ptr().cast::<c_char>(),
        serialized_executable_size: serialized.len(),
        loaded_executable: ptr::null_mut(),
        overridden_serialized_compile_options: ptr::null(),
        overridden_serialized_compile_options_size: 0,
        load_options: ptr::null_mut(),
    }
}

fn execute_options_with_non_donatable(non_donatable: &[i64]) -> PjrtExecuteOptions {
    let (ptr, len) = if non_donatable.is_empty() {
        (ptr::null(), 0)
    } else {
        (non_donatable.as_ptr(), non_donatable.len())
    };
    PjrtExecuteOptions {
        struct_size: offset_of!(PjrtExecuteOptions, num_custom_options) + size_of::<usize>(),
        extension_start: ptr::null_mut(),
        send_callbacks: ptr::null_mut(),
        recv_callbacks: ptr::null_mut(),
        num_send_ops: 0,
        num_recv_ops: 0,
        launch_id: 0,
        non_donatable_input_indices: ptr,
        num_non_donatable_input_indices: len,
        context: ptr::null_mut(),
        call_location: ptr::null(),
        num_tasks: 0,
        task_ids: ptr::null_mut(),
        incarnation_ids: ptr::null_mut(),
        multi_slice_config: ptr::null_mut(),
        use_major_to_minor_data_layout_for_callbacks: false,
        hlo_output_callbacks: ptr::null_mut(),
        num_hlo_output_callbacks: 0,
        custom_options: ptr::null(),
        num_custom_options: 0,
    }
}

fn single_device_execute_args(
    (executable, execute_device): (*mut c_void, *mut c_void),
    options: *mut PjrtExecuteOptions,
    (argument_lists, num_args): (*const *const *mut c_void, usize),
    output_lists: *const *mut *mut c_void,
    device_complete_events: *mut *mut c_void,
) -> Result<PjrtLoadedExecutableExecuteArgs> {
    ensure!(
        !executable.is_null(),
        "PJRT_LoadedExecutable_Execute executable is null"
    );
    ensure!(
        !execute_device.is_null(),
        "PJRT_LoadedExecutable_Execute execute_device is null"
    );
    Ok(PjrtLoadedExecutableExecuteArgs {
        struct_size: offset_of!(PjrtLoadedExecutableExecuteArgs, execute_device)
            + size_of::<*mut c_void>(),
        extension_start: ptr::null_mut(),
        executable,
        options,
        argument_lists,
        num_devices: 1,
        num_args,
        output_lists,
        device_complete_events,
        execute_device,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_usize_at<T>(val: &T, offset: usize) -> usize {
        let bytes =
            unsafe { slice::from_raw_parts(ptr::from_ref(val).cast::<u8>(), size_of::<T>()) };
        let mut raw = [0u8; size_of::<usize>()];
        raw.copy_from_slice(&bytes[offset..offset + size_of::<usize>()]);
        usize::from_ne_bytes(raw)
    }

    #[test]
    fn pjrt_abi_struct_sizes_and_slot_offsets_match_header() {
        assert_eq!(size_of::<PjrtApiVersion>(), 24);
        assert_eq!(size_of::<PjrtApiHeader>(), 40);
        assert_eq!(PjrtApi::slot_offset(SLOT_ERROR_DESTROY), 40);
        assert_eq!(PjrtApi::slot_offset(SLOT_CLIENT_CREATE), 120);
        assert_eq!(PjrtApi::slot_offset(SLOT_CLIENT_COMPILE), 200);
        assert_eq!(
            PjrtApi::slot_offset(SLOT_CLIENT_BUFFER_FROM_HOST_BUFFER),
            216
        );
        assert_eq!(PjrtApi::slot_offset(SLOT_DEVICE_MEMORY_STATS), 312);
        assert_eq!(PjrtApi::slot_offset(SLOT_EXECUTABLE_SERIALIZE), 432);
        assert_eq!(PjrtApi::slot_offset(SLOT_LOADED_EXECUTABLE_DESTROY), 440);
        assert_eq!(PjrtApi::slot_offset(SLOT_LOADED_EXECUTABLE_EXECUTE), 480);
        assert_eq!(
            PjrtApi::slot_offset(SLOT_EXECUTABLE_DESERIALIZE_AND_LOAD),
            488
        );
        assert_eq!(PjrtApi::slot_offset(SLOT_BUFFER_DIMENSIONS), 520);
        assert_eq!(PjrtApi::slot_offset(SLOT_BUFFER_COPY_TO_MEMORY), 776);
        assert_eq!(
            PjrtApi::slot_offset(SLOT_EXECUTABLE_GET_COMPILED_MEMORY_STATS),
            808
        );
        assert_eq!(PjrtApi::slot_offset(SLOT_CLIENT_DMA_MAP), 920);
        assert_eq!(PjrtApi::slot_offset(SLOT_CLIENT_DMA_UNMAP), 928);
        assert_eq!(
            offset_of!(PjrtExecutableSerializeArgs, serialized_executable_deleter)
                + size_of::<Option<unsafe extern "C" fn(*mut c_void)>>(),
            56
        );
        assert_eq!(size_of::<PjrtExecutableSerializeArgs>(), 56);
        assert_eq!(
            offset_of!(PjrtExecutableDeserializeAndLoadArgs, loaded_executable)
                + size_of::<*mut c_void>(),
            48
        );
        assert_eq!(
            offset_of!(PjrtExecutableDeserializeAndLoadArgs, load_options)
                + size_of::<*mut c_void>(),
            72
        );
        assert_eq!(size_of::<PjrtExecutableDeserializeAndLoadArgs>(), 72);

        // Trailing-padding checks matching PJRT_STRUCT_SIZE(T, last_field).
        assert_eq!(
            offset_of!(PjrtNamedValue, value_size) + size_of::<usize>(),
            56
        );
        assert_eq!(
            offset_of!(PjrtDeviceMemoryStatsArgs, peak_allocated_bytes_is_set) + size_of::<u8>(),
            201
        );
        assert_eq!(
            offset_of!(PjrtDeviceLocalHardwareIdArgs, local_hardware_id) + size_of::<c_int>(),
            28
        );
        assert_eq!(
            offset_of!(PjrtErrorGetCodeArgs, code) + size_of::<c_int>(),
            28
        );
        assert_eq!(
            offset_of!(PjrtBufferDimensionsArgs, num_dims) + size_of::<usize>(),
            40
        );
        assert_eq!(
            offset_of!(PjrtBufferMemoryLayoutTiled, num_tiles) + size_of::<usize>(),
            56
        );
        assert_eq!(
            offset_of!(PjrtBufferMemoryLayout, layout_type) + size_of::<c_int>(),
            76
        );
        assert_eq!(size_of::<PjrtBufferMemoryLayout>(), 80);
        assert_eq!(row_major_minor_to_major(0), Vec::<i64>::new());
        assert_eq!(row_major_minor_to_major(1), vec![0]);
        assert_eq!(row_major_minor_to_major(2), vec![1, 0]);
        assert_eq!(row_major_minor_to_major(3), vec![2, 1, 0]);
        assert_eq!(row_major_minor_to_major(4), vec![3, 2, 1, 0]);
        assert_eq!(BufferType::U8 as i32, 6);
        assert_eq!(BufferType::F32 as i32, 11);
        assert_eq!(BufferType::Bf16 as i32, 13);
        assert_eq!(HostSemantics::ImmutableOnlyDuringCall as i32, 0);
        assert_eq!(HostSemantics::ImmutableUntilTransferCompletes as i32, 1);
    }

    #[test]
    fn pjrt_event_d2h_named_values_handles_and_upload_sync_contracts() -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[repr(C)]
        struct FakeTable {
            header: PjrtApiHeader,
            slots: [*const c_void; 113],
        }
        static FAKE_TAG: u8 = 1;
        static EVENT_ERR_CALLS: AtomicUsize = AtomicUsize::new(0);
        static EVENT_AWAIT_CALLS: AtomicUsize = AtomicUsize::new(0);
        static EVENT_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);
        static BUF_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);
        static READY_EVENT_CALLS: AtomicUsize = AtomicUsize::new(0);
        static MEM_KIND_CALLS: AtomicUsize = AtomicUsize::new(0);
        static TO_HOST_REQ_BYTES: AtomicUsize = AtomicUsize::new(8);
        static TO_HOST_FAIL_WITH_EVENT: AtomicUsize = AtomicUsize::new(0);
        static TO_HOST_SAW_BAD_EMPTY_PTR: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "C" fn err_destroy(_: *mut PjrtErrorDestroyArgs) {}
        unsafe extern "C" fn err_message(args: *mut PjrtErrorMessageArgs) {
            unsafe {
                (*args).message = b"mock".as_ptr().cast::<c_char>();
                (*args).message_size = 4;
            }
        }
        unsafe extern "C" fn err_code(args: *mut PjrtErrorGetCodeArgs) -> *mut c_void {
            unsafe {
                (*args).code = 3;
            }
            ptr::null_mut()
        }
        unsafe extern "C" fn event_err_trap(_: *mut PjrtEventArgs) -> *mut c_void {
            EVENT_ERR_CALLS.fetch_add(1, Ordering::SeqCst);
            ptr::null_mut()
        }
        unsafe extern "C" fn event_await_ok(_: *mut PjrtEventArgs) -> *mut c_void {
            EVENT_AWAIT_CALLS.fetch_add(1, Ordering::SeqCst);
            ptr::null_mut()
        }
        unsafe extern "C" fn event_await_fail(_: *mut PjrtEventArgs) -> *mut c_void {
            EVENT_AWAIT_CALLS.fetch_add(1, Ordering::SeqCst);
            (&raw const FAKE_TAG).cast_mut().cast::<c_void>()
        }
        unsafe extern "C" fn event_destroy(_: *mut PjrtEventArgs) -> *mut c_void {
            EVENT_DESTROY_CALLS.fetch_add(1, Ordering::SeqCst);
            ptr::null_mut()
        }
        unsafe extern "C" fn buf_destroy(_: *mut PjrtBufferDestroyArgs) -> *mut c_void {
            BUF_DESTROY_CALLS.fetch_add(1, Ordering::SeqCst);
            ptr::null_mut()
        }
        unsafe extern "C" fn buf_ready_trap(_: *mut PjrtBufferReadyEventArgs) -> *mut c_void {
            READY_EVENT_CALLS.fetch_add(1, Ordering::SeqCst);
            ptr::null_mut()
        }
        unsafe extern "C" fn mem_kind_trap(_: *mut PjrtMemoryKindArgs) -> *mut c_void {
            MEM_KIND_CALLS.fetch_add(1, Ordering::SeqCst);
            ptr::null_mut()
        }
        unsafe extern "C" fn addr_mems_null(
            args: *mut PjrtDeviceAddressableMemoriesArgs,
        ) -> *mut c_void {
            static NULL_MEM: [*mut c_void; 1] = [ptr::null_mut()];
            unsafe {
                (*args).memories = NULL_MEM.as_ptr();
                (*args).num_memories = 1;
            }
            ptr::null_mut()
        }
        unsafe extern "C" fn buf_dims_2d(args: *mut PjrtBufferDimensionsArgs) -> *mut c_void {
            static DIMS: [i64; 2] = [2, 2];
            unsafe {
                (*args).dims = DIMS.as_ptr();
                (*args).num_dims = 2;
            }
            ptr::null_mut()
        }
        unsafe extern "C" fn buf_to_host_mock(args: *mut PjrtBufferToHostArgs) -> *mut c_void {
            let need = TO_HOST_REQ_BYTES.load(Ordering::SeqCst);
            unsafe {
                if (*args).dst.is_null() {
                    (*args).dst_size = need;
                    return ptr::null_mut();
                }
                if need == 0 && ((*args).dst as usize) == 1 {
                    TO_HOST_SAW_BAD_EMPTY_PTR.fetch_add(1, Ordering::SeqCst);
                }
                if TO_HOST_FAIL_WITH_EVENT.load(Ordering::SeqCst) != 0 {
                    (*args).event = (&raw const FAKE_TAG).cast_mut().cast::<c_void>();
                    return (&raw const FAKE_TAG).cast_mut().cast::<c_void>();
                }
            }
            ptr::null_mut()
        }
        unsafe extern "C" fn upload_ok(args: *mut PjrtBufferFromHostBufferArgs) -> *mut c_void {
            unsafe {
                (*args).buffer = (&raw const FAKE_TAG).cast_mut().cast::<c_void>();
                (*args).done_with_host_buffer = (&raw const FAKE_TAG).cast_mut().cast::<c_void>();
            }
            ptr::null_mut()
        }
        unsafe extern "C" fn upload_fail_with_res(
            args: *mut PjrtBufferFromHostBufferArgs,
        ) -> *mut c_void {
            unsafe {
                (*args).buffer = (&raw const FAKE_TAG).cast_mut().cast::<c_void>();
                (*args).done_with_host_buffer = (&raw const FAKE_TAG).cast_mut().cast::<c_void>();
            }
            (&raw const FAKE_TAG).cast_mut().cast::<c_void>()
        }

        let make_table = |await_fn: *const c_void, upload_fn: *const c_void| -> FakeTable {
            let mut tbl = FakeTable {
                header: PjrtApiHeader {
                    struct_size: size_of::<FakeTable>(),
                    extension_start: ptr::null_mut(),
                    version: PjrtApiVersion {
                        struct_size: size_of::<PjrtApiVersion>(),
                        extension_start: ptr::null_mut(),
                        major_version: 0,
                        minor_version: 90,
                    },
                },
                slots: [ptr::null(); 113],
            };
            tbl.slots[SLOT_ERROR_DESTROY - 3] = err_destroy as *const c_void;
            tbl.slots[SLOT_ERROR_MESSAGE - 3] = err_message as *const c_void;
            tbl.slots[SLOT_ERROR_GET_CODE - 3] = err_code as *const c_void;
            tbl.slots[SLOT_EVENT_DESTROY - 3] = event_destroy as *const c_void;
            tbl.slots[10 - 3] = event_err_trap as *const c_void;
            tbl.slots[SLOT_EVENT_AWAIT - 3] = await_fn;
            tbl.slots[SLOT_CLIENT_BUFFER_FROM_HOST_BUFFER - 3] = upload_fn;
            tbl.slots[SLOT_DEVICE_ADDRESSABLE_MEMORIES - 3] = addr_mems_null as *const c_void;
            tbl.slots[SLOT_MEMORY_KIND - 3] = mem_kind_trap as *const c_void;
            tbl.slots[SLOT_BUFFER_DESTROY - 3] = buf_destroy as *const c_void;
            tbl.slots[SLOT_BUFFER_DIMENSIONS - 3] = buf_dims_2d as *const c_void;
            tbl.slots[SLOT_BUFFER_TO_HOST_BUFFER - 3] = buf_to_host_mock as *const c_void;
            tbl.slots[SLOT_BUFFER_READY_EVENT - 3] = buf_ready_trap as *const c_void;
            tbl
        };
        let as_api = |tbl: &FakeTable| PjrtApi {
            header: &tbl.header as *const PjrtApiHeader,
            struct_size: size_of::<FakeTable>(),
            major_version: 0,
            minor_version: 90,
        };
        let fake_ptr = (&raw const FAKE_TAG).cast_mut().cast::<c_void>();

        // 1. await_and_destroy_event never invokes slot 10 (PJRT_Event_Error).
        let tbl_ok = make_table(event_await_ok as *const c_void, upload_ok as *const c_void);
        let api_ok = as_api(&tbl_ok);
        let d0 = EVENT_DESTROY_CALLS.load(Ordering::SeqCst);
        api_ok.await_and_destroy_event(fake_ptr, "ok")?;
        assert_eq!(EVENT_DESTROY_CALLS.load(Ordering::SeqCst), d0 + 1);
        let tbl_fail = make_table(
            event_await_fail as *const c_void,
            upload_fail_with_res as *const c_void,
        );
        let api_fail = as_api(&tbl_fail);
        assert!(api_fail.await_and_destroy_event(fake_ptr, "fail").is_err());
        assert_eq!(EVENT_DESTROY_CALLS.load(Ordering::SeqCst), d0 + 2);
        assert!(EVENT_AWAIT_CALLS.load(Ordering::SeqCst) >= 2);
        assert_eq!(EVENT_ERR_CALLS.load(Ordering::SeqCst), 0);

        // 2. buffer_to_host rejects oversized dst, avoids 0x1 on empty dst, and cleans up event on error.
        TO_HOST_REQ_BYTES.store(8, Ordering::SeqCst);
        TO_HOST_FAIL_WITH_EVENT.store(0, Ordering::SeqCst);
        assert!(api_ok.buffer_to_host(fake_ptr, &mut [0u8; 16]).is_err());
        api_ok.buffer_to_host(fake_ptr, &mut [0u8; 8])?;
        TO_HOST_REQ_BYTES.store(0, Ordering::SeqCst);
        api_ok.buffer_to_host(fake_ptr, &mut [])?;
        assert_eq!(TO_HOST_SAW_BAD_EMPTY_PTR.load(Ordering::SeqCst), 0);
        TO_HOST_REQ_BYTES.store(8, Ordering::SeqCst);
        TO_HOST_FAIL_WITH_EVENT.store(1, Ordering::SeqCst);
        let d1 = EVENT_DESTROY_CALLS.load(Ordering::SeqCst);
        assert!(api_ok.buffer_to_host(fake_ptr, &mut [0u8; 8]).is_err());
        assert_eq!(EVENT_DESTROY_CALLS.load(Ordering::SeqCst), d1 + 1);

        // 3. decode_named_values / checked_bytes_to_string null checks & u8 C bool safety.
        assert!(decode_named_values(ptr::null(), 1).is_err());
        assert!(checked_bytes_to_string(ptr::null(), 4, "test").is_err());
        let name = b"flag";
        let bad_arr = PjrtNamedValue {
            struct_size: size_of::<PjrtNamedValue>(),
            extension_start: ptr::null_mut(),
            name: name.as_ptr().cast::<c_char>(),
            name_size: name.len(),
            value_type: 2,
            value: PjrtNamedValueUnion {
                int64_array_value: ptr::null(),
            },
            value_size: 3,
        };
        assert!(decode_named_values(&bad_arr, 1).is_err());
        let raw_bool = PjrtNamedValue {
            struct_size: size_of::<PjrtNamedValue>(),
            extension_start: ptr::null_mut(),
            name: name.as_ptr().cast::<c_char>(),
            name_size: name.len(),
            value_type: 4,
            value: PjrtNamedValueUnion { bool_value: 2u8 },
            value_size: 0,
        };
        let decoded = decode_named_values(&raw_bool, 1)?;
        assert!(matches!(decoded.get("flag"), Some(AttrValue::Bool(true))));

        // 4. Null-handle guards and error-path cleanup.
        let mut opts = PjrtExecuteOptions {
            struct_size: offset_of!(PjrtExecuteOptions, num_custom_options) + size_of::<usize>(),
            extension_start: ptr::null_mut(),
            send_callbacks: ptr::null_mut(),
            recv_callbacks: ptr::null_mut(),
            num_send_ops: 0,
            num_recv_ops: 0,
            launch_id: 0,
            non_donatable_input_indices: ptr::null(),
            num_non_donatable_input_indices: 0,
            context: ptr::null_mut(),
            call_location: ptr::null(),
            num_tasks: 0,
            task_ids: ptr::null_mut(),
            incarnation_ids: ptr::null_mut(),
            multi_slice_config: ptr::null_mut(),
            use_major_to_minor_data_layout_for_callbacks: false,
            hlo_output_callbacks: ptr::null_mut(),
            num_hlo_output_callbacks: 0,
            custom_options: ptr::null(),
            num_custom_options: 0,
        };
        let mut ev = ptr::null_mut();
        assert!(
            single_device_execute_args(
                (ptr::null_mut(), fake_ptr),
                &mut opts,
                (ptr::null(), 0),
                ptr::null(),
                &mut ev,
            )
            .is_err()
        );
        assert!(api_ok.device_addressable_memories(fake_ptr).is_err());
        assert_eq!(MEM_KIND_CALLS.load(Ordering::SeqCst), 0);
        let data = [1.0f32; 4];
        let make_spec =
            |dims: &'static [i64], device: *mut c_void, memory: *mut c_void| HostBufferSpec {
                data: data.as_ptr().cast::<c_void>(),
                buffer_type: BufferType::F32,
                dims,
                semantics: HostSemantics::ImmutableUntilTransferCompletes,
                device,
                memory,
            };
        assert!(
            unsafe {
                api_ok.buffer_from_host_buffer_async(
                    ptr::null_mut(),
                    make_spec(&[4], fake_ptr, ptr::null_mut()),
                )
            }
            .is_err()
        );
        assert!(
            unsafe {
                api_ok.buffer_from_host_buffer_async(
                    fake_ptr,
                    make_spec(&[4], ptr::null_mut(), ptr::null_mut()),
                )
            }
            .is_err()
        );
        assert!(
            unsafe {
                api_ok.buffer_from_host_buffer_async(fake_ptr, make_spec(&[4], fake_ptr, fake_ptr))
            }
            .is_err()
        );
        assert!(
            unsafe {
                api_ok.buffer_from_host_buffer_async(
                    fake_ptr,
                    make_spec(&[-1], fake_ptr, ptr::null_mut()),
                )
            }
            .is_err()
        );
        let b0 = BUF_DESTROY_CALLS.load(Ordering::SeqCst);
        let d2 = EVENT_DESTROY_CALLS.load(Ordering::SeqCst);
        assert!(
            unsafe {
                api_fail.buffer_from_host_buffer_async(
                    fake_ptr,
                    make_spec(&[4], fake_ptr, ptr::null_mut()),
                )
            }
            .is_err()
        );
        assert_eq!(BUF_DESTROY_CALLS.load(Ordering::SeqCst), b0 + 1);
        assert_eq!(EVENT_DESTROY_CALLS.load(Ordering::SeqCst), d2 + 1);
        assert!(unsafe { api_ok.dma_map(fake_ptr, fake_ptr, 0) }.is_err());
        assert!(unsafe { api_ok.dma_map(fake_ptr, ptr::null_mut(), 16) }.is_err());
        assert!(unsafe { api_ok.dma_unmap(fake_ptr, ptr::null_mut()) }.is_err());

        // 5. buffer_from_host_buffer skips redundant PJRT_Buffer_ReadyEvent sync.
        let r0 = READY_EVENT_CALLS.load(Ordering::SeqCst);
        let uploaded = unsafe {
            api_ok.buffer_from_host_buffer(fake_ptr, make_spec(&[4], fake_ptr, ptr::null_mut()))?
        };
        assert_eq!(uploaded, fake_ptr);
        assert_eq!(READY_EVENT_CALLS.load(Ordering::SeqCst), r0);
        Ok(())
    }

    #[test]
    fn single_device_compile_options_and_execute_args_carry_selected_device() -> Result<()> {
        let opts_dev0 = single_device_compile_options(0)?;
        let opts_dev3 = single_device_compile_options(3)?;
        let opts_dev130 = single_device_compile_options(130)?;

        // CompileOptionsProto(3) -> ExecutableBuildOptionsProto(1=-1, 4=1, 5=1, 9=DeviceAssignmentProto(1=1, 2=1, 3=[3])).
        let expected_dev3: [u8; 28] = [
            0x1a, 0x1a, 0x08, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01, 0x20,
            0x01, 0x28, 0x01, 0x4a, 0x09, 0x08, 0x01, 0x10, 0x01, 0x1a, 0x03, 0x0a, 0x01, 0x03,
        ];
        assert_eq!(opts_dev3, expected_dev3);
        assert_eq!(opts_dev0[..27], expected_dev3[..27]);
        assert_eq!(opts_dev0[27], 0x00);
        assert_ne!(opts_dev3, opts_dev0);
        assert_eq!(opts_dev130.len(), 29);
        assert_eq!(&opts_dev130[25..], &[0x0a, 0x02, 0x82, 0x01]);
        assert!(single_device_compile_options(-1).is_err());

        // Inspect raw C struct bytes for PJRT_Client_Compile_Args.
        let mut fake_client = 0x1111usize;
        let program = PjrtProgram {
            struct_size: offset_of!(PjrtProgram, format_size) + size_of::<usize>(),
            extension_start: ptr::null_mut(),
            code: ptr::null_mut(),
            code_size: 0,
            format: ptr::null(),
            format_size: 0,
        };
        let compile_args = client_compile_args(
            ptr::from_mut(&mut fake_client).cast::<c_void>(),
            &program,
            &opts_dev3,
        );
        assert_eq!(
            read_usize_at(
                &compile_args,
                offset_of!(PjrtClientCompileArgs, struct_size)
            ),
            offset_of!(PjrtClientCompileArgs, executable) + size_of::<*mut c_void>()
        );
        let raw_opts_ptr = read_usize_at(
            &compile_args,
            offset_of!(PjrtClientCompileArgs, compile_options),
        );
        let raw_opts_len = read_usize_at(
            &compile_args,
            offset_of!(PjrtClientCompileArgs, compile_options_size),
        );
        assert_eq!(raw_opts_ptr, opts_dev3.as_ptr() as usize);
        assert_eq!(raw_opts_len, opts_dev3.len());
        let raw_opts_slice =
            unsafe { slice::from_raw_parts(raw_opts_ptr as *const u8, raw_opts_len) };
        assert_eq!(raw_opts_slice, expected_dev3);

        // Inspect raw C struct bytes for PJRT_LoadedExecutable_Execute_Args.
        let mut fake_exec = 0x2222usize;
        let mut fake_dev0 = 0x3000usize;
        let mut fake_dev3 = 0x3003usize;
        let addressable = [
            ptr::from_mut(&mut fake_dev0).cast::<c_void>(),
            ptr::from_mut(&mut fake_dev3).cast::<c_void>(),
        ];
        let mut options = PjrtExecuteOptions {
            struct_size: offset_of!(PjrtExecuteOptions, num_custom_options) + size_of::<usize>(),
            extension_start: ptr::null_mut(),
            send_callbacks: ptr::null_mut(),
            recv_callbacks: ptr::null_mut(),
            num_send_ops: 0,
            num_recv_ops: 0,
            launch_id: 0,
            non_donatable_input_indices: ptr::null(),
            num_non_donatable_input_indices: 0,
            context: ptr::null_mut(),
            call_location: ptr::null(),
            num_tasks: 0,
            task_ids: ptr::null_mut(),
            incarnation_ids: ptr::null_mut(),
            multi_slice_config: ptr::null_mut(),
            use_major_to_minor_data_layout_for_callbacks: false,
            hlo_output_callbacks: ptr::null_mut(),
            num_hlo_output_callbacks: 0,
            custom_options: ptr::null(),
            num_custom_options: 0,
        };
        let mut event: *mut c_void = ptr::null_mut();
        let exec_args = single_device_execute_args(
            (
                ptr::from_mut(&mut fake_exec).cast::<c_void>(),
                addressable[1],
            ),
            &mut options,
            (ptr::null(), 0),
            ptr::null(),
            &mut event,
        )?;
        assert_eq!(
            read_usize_at(
                &exec_args,
                offset_of!(PjrtLoadedExecutableExecuteArgs, struct_size)
            ),
            offset_of!(PjrtLoadedExecutableExecuteArgs, execute_device) + size_of::<*mut c_void>()
        );
        assert_eq!(
            read_usize_at(
                &exec_args,
                offset_of!(PjrtLoadedExecutableExecuteArgs, num_devices)
            ),
            1
        );
        let raw_exec_device = read_usize_at(
            &exec_args,
            offset_of!(PjrtLoadedExecutableExecuteArgs, execute_device),
        );
        assert_eq!(raw_exec_device, addressable[1] as usize);
        assert_ne!(raw_exec_device, 0);
        assert_ne!(raw_exec_device, addressable[0] as usize);

        assert!(
            single_device_execute_args(
                (
                    ptr::from_mut(&mut fake_exec).cast::<c_void>(),
                    ptr::null_mut()
                ),
                &mut options,
                (ptr::null(), 0),
                ptr::null(),
                &mut event,
            )
            .is_err()
        );

        // Inspect raw C struct bytes for PJRT_Executable_DeserializeAndLoad_Args and non_donatable options.
        let payload = [0x11u8, 0x22, 0x33, 0x44];
        let deser_args =
            deserialize_and_load_args(ptr::from_mut(&mut fake_client).cast::<c_void>(), &payload);
        assert_eq!(
            read_usize_at(
                &deser_args,
                offset_of!(PjrtExecutableDeserializeAndLoadArgs, struct_size)
            ),
            48
        );
        assert_eq!(
            read_usize_at(
                &deser_args,
                offset_of!(PjrtExecutableDeserializeAndLoadArgs, serialized_executable)
            ),
            payload.as_ptr() as usize
        );
        assert_eq!(
            read_usize_at(
                &deser_args,
                offset_of!(
                    PjrtExecutableDeserializeAndLoadArgs,
                    serialized_executable_size
                )
            ),
            payload.len()
        );

        let non_donatable = [0i64, 3i64];
        let opts_nd = execute_options_with_non_donatable(&non_donatable);
        assert_eq!(
            read_usize_at(
                &opts_nd,
                offset_of!(PjrtExecuteOptions, non_donatable_input_indices)
            ),
            non_donatable.as_ptr() as usize
        );
        assert_eq!(
            read_usize_at(
                &opts_nd,
                offset_of!(PjrtExecuteOptions, num_non_donatable_input_indices)
            ),
            non_donatable.len()
        );
        let opts_empty = execute_options_with_non_donatable(&[]);
        assert_eq!(
            read_usize_at(
                &opts_empty,
                offset_of!(PjrtExecuteOptions, non_donatable_input_indices)
            ),
            0
        );
        assert_eq!(
            read_usize_at(
                &opts_empty,
                offset_of!(PjrtExecuteOptions, num_non_donatable_input_indices)
            ),
            0
        );
        Ok(())
    }
}
