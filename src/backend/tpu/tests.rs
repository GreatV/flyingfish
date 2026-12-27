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
        resolve_target_memory_handle(dev_ptr, &valid, Some(&mems[1]))?,
        (ptr::null_mut(), pinned_ptr)
    );
    assert!(resolve_target_memory_handle(dev_ptr, &[ptr::null_mut()], Some(&null_info)).is_err());
    assert!(resolve_target_memory_handle(dev_ptr, &valid, Some(&foreign_info)).is_err());

    let client_a = Rc::new(0x1111usize);
    let client_a_clone = Rc::clone(&client_a);
    let client_b = Rc::new(0x1111usize);
    ensure_same_client(&client_a, &client_a_clone, "copy_buffer_to_default_hbm")?;
    assert!(ensure_same_client(&client_a, &client_b, "copy_buffer_to_default_hbm").is_err());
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
    for bad_peak in [-1i64, weight_bytes as i64] {
        assert!(
            validated_compiled_peak_bytes(
                &stats_with_peak(bad_peak),
                weight_bytes,
                "image DiT block",
            )
            .is_err()
        );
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
    assert!(resolve_non_donatable_indices(&aliased, &[false, true, false]).is_err());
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
    assert_eq!(k0, executable_cache_key(&base_attrs, mlir_a));
    assert_ne!(k0, executable_cache_key(&base_attrs, mlir_b));

    let check_diff = |mutate: fn(&mut DeviceAttributes)| {
        let mut d = base_attrs.clone();
        mutate(&mut d);
        assert_ne!(k0, executable_cache_key(&d, mlir_a));
    };
    check_diff(|a| a.chip_kind = "TPU v5 lite".into());
    check_diff(|a| a.platform_version = "PJRT C API\nlibtpu version 0.0.2".into());
    check_diff(|a| a.device_id = 1);
    check_diff(|a| a.pjrt_minor = 59);
    check_diff(|a| a.total_devices = 4);
    check_diff(|a| {
        a.device_attributes
            .insert("core_count".into(), AttrValue::Int64(2));
    });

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

mod audio_video_vae_gate;
mod image_gate;
mod video_gate;
