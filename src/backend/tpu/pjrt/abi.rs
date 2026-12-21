use super::*;

pub(crate) const PJRT_API_MAJOR_EXPECTED: c_int = 0;

pub(super) const SLOT_ERROR_DESTROY: usize = 3;
pub(super) const SLOT_ERROR_MESSAGE: usize = 4;
pub(super) const SLOT_ERROR_GET_CODE: usize = 5;
pub(super) const SLOT_PLUGIN_INITIALIZE: usize = 6;
pub(super) const SLOT_PLUGIN_ATTRIBUTES: usize = 7;
pub(super) const SLOT_EVENT_DESTROY: usize = 8;
pub(super) const SLOT_EVENT_AWAIT: usize = 11;
pub(super) const SLOT_CLIENT_CREATE: usize = 13;
pub(super) const SLOT_CLIENT_DESTROY: usize = 14;
pub(super) const SLOT_CLIENT_PLATFORM_NAME: usize = 15;
pub(super) const SLOT_CLIENT_PLATFORM_VERSION: usize = 17;
pub(super) const SLOT_CLIENT_DEVICES: usize = 18;
pub(super) const SLOT_CLIENT_ADDRESSABLE_DEVICES: usize = 19;
pub(super) const SLOT_CLIENT_COMPILE: usize = 23;
pub(super) const SLOT_CLIENT_BUFFER_FROM_HOST_BUFFER: usize = 25;
pub(super) const SLOT_DEVICE_DESCRIPTION_ID: usize = 26;
pub(super) const SLOT_DEVICE_DESCRIPTION_ATTRIBUTES: usize = 28;
pub(super) const SLOT_DEVICE_DESCRIPTION_KIND: usize = 29;
pub(super) const SLOT_DEVICE_DESCRIPTION_DEBUG_STRING: usize = 30;
pub(super) const SLOT_DEVICE_GET_DESCRIPTION: usize = 32;
pub(super) const SLOT_DEVICE_LOCAL_HARDWARE_ID: usize = 34;
pub(super) const SLOT_DEVICE_ADDRESSABLE_MEMORIES: usize = 35;
pub(super) const SLOT_DEVICE_DEFAULT_MEMORY: usize = 36;
pub(super) const SLOT_DEVICE_MEMORY_STATS: usize = 37;
pub(super) const SLOT_MEMORY_KIND: usize = 39;
pub(super) const SLOT_EXECUTABLE_DESTROY: usize = 43;
pub(super) const SLOT_EXECUTABLE_NUM_OUTPUTS: usize = 47;
pub(super) const SLOT_EXECUTABLE_SERIALIZE: usize = 52;
pub(super) const SLOT_LOADED_EXECUTABLE_DESTROY: usize = 53;
pub(super) const SLOT_LOADED_EXECUTABLE_GET_EXECUTABLE: usize = 54;
pub(super) const SLOT_LOADED_EXECUTABLE_EXECUTE: usize = 58;
pub(super) const SLOT_EXECUTABLE_DESERIALIZE_AND_LOAD: usize = 59;
pub(super) const SLOT_BUFFER_DESTROY: usize = 61;
pub(super) const SLOT_BUFFER_DIMENSIONS: usize = 63;
pub(super) const SLOT_BUFFER_ON_DEVICE_SIZE_IN_BYTES: usize = 67;
pub(super) const SLOT_BUFFER_TO_HOST_BUFFER: usize = 73;
pub(super) const SLOT_BUFFER_READY_EVENT: usize = 75;
pub(super) const SLOT_BUFFER_COPY_TO_MEMORY: usize = 95;
pub(super) const SLOT_EXECUTABLE_GET_COMPILED_MEMORY_STATS: usize = 99;
pub(super) const SLOT_CLIENT_DMA_MAP: usize = 113;
pub(super) const SLOT_CLIENT_DMA_UNMAP: usize = 114;
pub(super) const PJRT_BUFFER_MEMORY_LAYOUT_TYPE_TILED: c_int = 0;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct PjrtApiVersion {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub major_version: c_int,
    pub minor_version: c_int,
}

#[repr(C)]
pub(super) struct PjrtApiHeader {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) version: PjrtApiVersion,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) union PjrtNamedValueUnion {
    pub(super) string_value: *const c_char,
    pub(super) int64_value: i64,
    pub(super) int64_array_value: *const i64,
    pub(super) float_value: f32,
    pub(super) bool_value: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct PjrtNamedValue {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) name: *const c_char,
    pub(super) name_size: usize,
    pub(super) value_type: c_int,
    pub(super) value: PjrtNamedValueUnion,
    pub(super) value_size: usize,
}

#[repr(C)]
pub(super) struct PjrtErrorDestroyArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) error: *mut c_void,
}

#[repr(C)]
pub(super) struct PjrtErrorMessageArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) error: *const c_void,
    pub(super) message: *const c_char,
    pub(super) message_size: usize,
}

#[repr(C)]
pub(super) struct PjrtErrorGetCodeArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) error: *const c_void,
    pub(super) code: c_int,
}

#[repr(C)]
pub(super) struct PjrtPluginInitializeArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
}

#[repr(C)]
pub(super) struct PjrtPluginAttributesArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) attributes: *const PjrtNamedValue,
    pub(super) num_attributes: usize,
}

#[repr(C)]
pub(super) struct PjrtEventArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) event: *mut c_void,
}

#[repr(C)]
pub(super) struct PjrtClientCreateArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) create_options: *const PjrtNamedValue,
    pub(super) num_options: usize,
    pub(super) kv_get_callback: *const c_void,
    pub(super) kv_get_user_arg: *mut c_void,
    pub(super) kv_put_callback: *const c_void,
    pub(super) kv_put_user_arg: *mut c_void,
    pub(super) client: *mut c_void,
    pub(super) kv_try_get_callback: *const c_void,
    pub(super) kv_try_get_user_arg: *mut c_void,
}

#[repr(C)]
pub(super) struct PjrtClientDestroyArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) client: *mut c_void,
}

#[repr(C)]
pub(super) struct PjrtClientStringArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) client: *mut c_void,
    pub(super) data: *const c_char,
    pub(super) size: usize,
}

#[repr(C)]
pub(super) struct PjrtClientDevicesArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) client: *mut c_void,
    pub(super) devices: *const *mut c_void,
    pub(super) num_devices: usize,
}

#[repr(C)]
pub(super) struct PjrtProgram {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) code: *mut c_char,
    pub(super) code_size: usize,
    pub(super) format: *const c_char,
    pub(super) format_size: usize,
}

#[repr(C)]
pub(super) struct PjrtClientCompileArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) client: *mut c_void,
    pub(super) program: *const PjrtProgram,
    pub(super) compile_options: *const c_char,
    pub(super) compile_options_size: usize,
    pub(super) executable: *mut c_void,
}

#[repr(C)]
pub(super) struct PjrtBufferFromHostBufferArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) client: *mut c_void,
    pub(super) data: *const c_void,
    pub(super) buffer_type: c_int,
    pub(super) dims: *const i64,
    pub(super) num_dims: usize,
    pub(super) byte_strides: *const i64,
    pub(super) num_byte_strides: usize,
    pub(super) host_buffer_semantics: c_int,
    pub(super) device: *mut c_void,
    pub(super) memory: *mut c_void,
    pub(super) device_layout: *mut c_void,
    pub(super) done_with_host_buffer: *mut c_void,
    pub(super) buffer: *mut c_void,
}

#[repr(C)]
pub(super) struct PjrtClientDmaMapArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) client: *mut c_void,
    pub(super) data: *mut c_void,
    pub(super) size: usize,
}

#[repr(C)]
pub(super) struct PjrtClientDmaUnmapArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) client: *mut c_void,
    pub(super) data: *mut c_void,
}

#[repr(C)]
pub(super) struct PjrtDeviceGetDescriptionArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) device: *mut c_void,
    pub(super) device_description: *mut c_void,
}

#[repr(C)]
pub(super) struct PjrtDeviceLocalHardwareIdArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) device: *mut c_void,
    pub(super) local_hardware_id: c_int,
}

#[repr(C)]
pub(super) struct PjrtDeviceAddressableMemoriesArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) device: *mut c_void,
    pub(super) memories: *const *mut c_void,
    pub(super) num_memories: usize,
}

#[repr(C)]
pub(super) struct PjrtDeviceDefaultMemoryArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) device: *mut c_void,
    pub(super) memory: *mut c_void,
}

#[repr(C)]
pub(super) struct PjrtDeviceMemoryStatsArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) device: *mut c_void,
    pub(super) bytes_in_use: i64,
    pub(super) peak_bytes_in_use: i64,
    pub(super) peak_bytes_in_use_is_set: u8,
    pub(super) num_allocs: i64,
    pub(super) num_allocs_is_set: u8,
    pub(super) largest_alloc_size: i64,
    pub(super) largest_alloc_size_is_set: u8,
    pub(super) bytes_limit: i64,
    pub(super) bytes_limit_is_set: u8,
    pub(super) bytes_reserved: i64,
    pub(super) bytes_reserved_is_set: u8,
    pub(super) peak_bytes_reserved: i64,
    pub(super) peak_bytes_reserved_is_set: u8,
    pub(super) bytes_reservable_limit: i64,
    pub(super) bytes_reservable_limit_is_set: u8,
    pub(super) largest_free_block_bytes: i64,
    pub(super) largest_free_block_bytes_is_set: u8,
    pub(super) pool_bytes: i64,
    pub(super) pool_bytes_is_set: u8,
    pub(super) peak_pool_bytes: i64,
    pub(super) peak_pool_bytes_is_set: u8,
    pub(super) peak_allocated_bytes: i64,
    pub(super) peak_allocated_bytes_is_set: u8,
}

#[repr(C)]
pub(super) struct PjrtDeviceDescriptionIdArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) device_description: *mut c_void,
    pub(super) id: c_int,
}

#[repr(C)]
pub(super) struct PjrtDeviceDescriptionStringArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) device_description: *mut c_void,
    pub(super) data: *const c_char,
    pub(super) size: usize,
}

#[repr(C)]
pub(super) struct PjrtDeviceDescriptionAttributesArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) device_description: *mut c_void,
    pub(super) num_attributes: usize,
    pub(super) attributes: *const PjrtNamedValue,
}

#[repr(C)]
pub(super) struct PjrtMemoryKindArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) memory: *mut c_void,
    pub(super) kind: *const c_char,
    pub(super) kind_size: usize,
}

#[repr(C)]
pub(super) struct PjrtExecutableDestroyArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) executable: *mut c_void,
}

#[repr(C)]
pub(super) struct PjrtExecutableNumOutputsArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) executable: *mut c_void,
    pub(super) num_outputs: usize,
}

#[repr(C)]
pub(super) struct PjrtExecutableCompiledMemoryStatsArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) executable: *mut c_void,
    pub(super) generated_code_size_in_bytes: i64,
    pub(super) argument_size_in_bytes: i64,
    pub(super) output_size_in_bytes: i64,
    pub(super) alias_size_in_bytes: i64,
    pub(super) temp_size_in_bytes: i64,
    pub(super) host_generated_code_size_in_bytes: i64,
    pub(super) host_argument_size_in_bytes: i64,
    pub(super) host_output_size_in_bytes: i64,
    pub(super) host_alias_size_in_bytes: i64,
    pub(super) host_temp_size_in_bytes: i64,
    pub(super) peak_memory_in_bytes: i64,
    pub(super) total_size_in_bytes: i64,
    pub(super) total_allocation_bytes: i64,
    pub(super) indefinite_allocations: i64,
    pub(super) peak_unpadded_heap_bytes: i64,
}

#[repr(C)]
pub(super) struct PjrtLoadedExecutableGetExecutableArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) loaded_executable: *mut c_void,
    pub(super) executable: *mut c_void,
}

#[repr(C)]
pub(super) struct PjrtExecutableSerializeArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) executable: *const c_void,
    pub(super) serialized_bytes: *const c_char,
    pub(super) serialized_bytes_size: usize,
    pub(super) serialized_executable: *mut c_void,
    pub(super) serialized_executable_deleter: Option<unsafe extern "C" fn(*mut c_void)>,
}

#[repr(C)]
pub(super) struct PjrtExecutableDeserializeAndLoadArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) client: *mut c_void,
    pub(super) serialized_executable: *const c_char,
    pub(super) serialized_executable_size: usize,
    pub(super) loaded_executable: *mut c_void,
    pub(super) overridden_serialized_compile_options: *const c_char,
    pub(super) overridden_serialized_compile_options_size: usize,
    pub(super) load_options: *mut c_void,
}

#[repr(C)]
pub(super) struct PjrtExecuteOptions {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) send_callbacks: *mut *mut c_void,
    pub(super) recv_callbacks: *mut *mut c_void,
    pub(super) num_send_ops: usize,
    pub(super) num_recv_ops: usize,
    pub(super) launch_id: c_int,
    pub(super) non_donatable_input_indices: *const i64,
    pub(super) num_non_donatable_input_indices: usize,
    pub(super) context: *mut c_void,
    pub(super) call_location: *const c_char,
    pub(super) num_tasks: usize,
    pub(super) task_ids: *mut c_int,
    pub(super) incarnation_ids: *mut i64,
    pub(super) multi_slice_config: *mut c_void,
    pub(super) use_major_to_minor_data_layout_for_callbacks: bool,
    pub(super) hlo_output_callbacks: *mut c_void,
    pub(super) num_hlo_output_callbacks: usize,
    pub(super) custom_options: *const PjrtNamedValue,
    pub(super) num_custom_options: usize,
}

#[repr(C)]
pub(super) struct PjrtLoadedExecutableExecuteArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) executable: *mut c_void,
    pub(super) options: *mut PjrtExecuteOptions,
    pub(super) argument_lists: *const *const *mut c_void,
    pub(super) num_devices: usize,
    pub(super) num_args: usize,
    pub(super) output_lists: *const *mut *mut c_void,
    pub(super) device_complete_events: *mut *mut c_void,
    pub(super) execute_device: *mut c_void,
}

#[repr(C)]
pub(super) struct PjrtBufferDestroyArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) buffer: *mut c_void,
}

#[repr(C)]
pub(super) struct PjrtBufferOnDeviceSizeArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) buffer: *mut c_void,
    pub(super) on_device_size_in_bytes: usize,
}

#[repr(C)]
pub(super) struct PjrtBufferDimensionsArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) buffer: *mut c_void,
    pub(super) dims: *const i64,
    pub(super) num_dims: usize,
}

#[repr(C)]
pub(super) struct PjrtBufferMemoryLayoutTiled {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) minor_to_major: *const i64,
    pub(super) minor_to_major_size: usize,
    pub(super) tile_dims: *const i64,
    pub(super) tile_dim_sizes: *const usize,
    pub(super) num_tiles: usize,
}

// `PJRT_Buffer_MemoryLayout` holds a C union of `tiled` (56 B, align 8) and `strides` (32 B, align 8),
// so embedding `tiled` directly has identical size, alignment, and `layout_type` offset (72).
#[repr(C)]
pub(super) struct PjrtBufferMemoryLayout {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) tiled: PjrtBufferMemoryLayoutTiled,
    pub(super) layout_type: c_int,
}

#[repr(C)]
pub(super) struct PjrtBufferToHostArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) src: *mut c_void,
    pub(super) host_layout: *mut PjrtBufferMemoryLayout,
    pub(super) dst: *mut c_void,
    pub(super) dst_size: usize,
    pub(super) event: *mut c_void,
}

#[repr(C)]
pub(super) struct PjrtBufferReadyEventArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) buffer: *mut c_void,
    pub(super) event: *mut c_void,
}

#[repr(C)]
pub(super) struct PjrtBufferCopyToMemoryArgs {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut c_void,
    pub(super) buffer: *mut c_void,
    pub(super) dst_memory: *mut c_void,
    pub(super) dst_buffer: *mut c_void,
}
