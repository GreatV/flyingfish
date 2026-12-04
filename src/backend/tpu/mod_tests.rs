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
        release_host_dma_region_if_unmapped(region.ptr, region.mapped_len, region.mlocked, false)
    };
    assert!(!released_on_err);
    {
        let retained = unsafe { slice::from_raw_parts(region.ptr.cast::<u8>(), region.mapped_len) };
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
