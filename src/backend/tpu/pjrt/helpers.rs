use super::*;
use std::{ffi::CStr, slice};

pub(super) fn dlerror_string() -> String {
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

pub(super) unsafe fn checked_raw_slice<'a, T>(
    ptr: *const T,
    len: usize,
    context: &str,
) -> Result<&'a [T]> {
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

pub(super) fn bytes_to_string(ptr: *const c_char, len: usize) -> String {
    if ptr.is_null() || len == 0 || len > isize::MAX as usize {
        return String::new();
    }
    let bytes = unsafe { slice::from_raw_parts(ptr as *const u8, len) };
    String::from_utf8_lossy(bytes).into_owned()
}

pub(super) fn checked_bytes_to_string(
    ptr: *const c_char,
    len: usize,
    context: &str,
) -> Result<String> {
    let bytes = unsafe { checked_raw_slice(ptr.cast::<u8>(), len, context)? };
    Ok(String::from_utf8_lossy(bytes).into_owned())
}

pub(super) fn decode_named_values(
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
pub(super) fn row_major_minor_to_major(rank: usize) -> Vec<i64> {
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

pub(super) fn client_compile_args(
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

pub(super) fn deserialize_and_load_args(
    client: *mut c_void,
    serialized: &[u8],
) -> PjrtExecutableDeserializeAndLoadArgs {
    PjrtExecutableDeserializeAndLoadArgs {
        struct_size: offset_of!(PjrtExecutableDeserializeAndLoadArgs, load_options)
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

pub(super) fn execute_options_with_non_donatable(non_donatable: &[i64]) -> PjrtExecuteOptions {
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

pub(super) fn single_device_execute_args(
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
