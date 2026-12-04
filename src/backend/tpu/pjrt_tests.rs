use super::*;

fn read_usize_at<T>(val: &T, offset: usize) -> usize {
    let bytes = unsafe { slice::from_raw_parts(ptr::from_ref(val).cast::<u8>(), size_of::<T>()) };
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
        offset_of!(PjrtExecutableDeserializeAndLoadArgs, load_options) + size_of::<*mut c_void>(),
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
        static NULL_MEM: [usize; 1] = [0];
        unsafe {
            (*args).memories = NULL_MEM.as_ptr().cast::<*mut c_void>();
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
            api_fail
                .buffer_from_host_buffer_async(fake_ptr, make_spec(&[4], fake_ptr, ptr::null_mut()))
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
        0x1a, 0x1a, 0x08, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01, 0x20, 0x01,
        0x28, 0x01, 0x4a, 0x09, 0x08, 0x01, 0x10, 0x01, 0x1a, 0x03, 0x0a, 0x01, 0x03,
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
    let raw_opts_slice = unsafe { slice::from_raw_parts(raw_opts_ptr as *const u8, raw_opts_len) };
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
        72
    );
    assert_eq!(BufferType::Pred as i32, 1);
    assert_eq!(BufferType::Pred.byte_width(), 1);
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
