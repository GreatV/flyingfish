use super::super::*;

#[test]
fn d128_exact_length_and_offsets() -> Result<()> {
    assert_eq!(decode_kv_length(128, 129)?, 128);
    assert!(decode_kv_length(0, 129).is_err());
    assert!(decode_kv_length(130, 129).is_err());
    let width = 32 * 128;
    assert_eq!(decode_row_span("Q", width + 8, 8, width)?, 8..width + 8);
    assert!(decode_row_span("output", width - 1, 0, width).is_err());
    assert!(decode_row_span("output", width + 8, 9, width).is_err());
    assert!(decode_row_span("output", width, usize::MAX, width).is_err());
    Ok(())
}

#[test]
fn ring_decode_derives_largest_spill_free_pack_from_device_resources() -> Result<()> {
    let make_info = |arch, sms, shared_bytes, sm_shared_bytes| DeviceInfo {
        name: String::new(),
        arch,
        sms,
        l2_bytes: 0,
        warp: 32,
        max_threads: 1024,
        shared_bytes,
        sm_shared_bytes,
        cooperative: true,
        optin_shared_bytes: shared_bytes,
        clock_khz: 1_000_000,
        memory_bytes_per_second: 1.0,
    };
    let gfx1151 = make_info(
        crate::backend::setup::DeviceArchitecture::Hip("gfx1151".into()),
        20,
        65_536,
        65_536,
    );
    let kernel = |pack: u32, registers, local_bytes, resident_blocks| {
        (
            pack,
            KernelResources {
                registers,
                local_bytes,
                static_shared_bytes: 0,
                dynamic_shared_bytes: pack * 4640,
                max_threads_per_block: 1024,
                resident_blocks,
            },
        )
    };
    let strix_packs = [
        kernel(1, 52, 0, 14),
        kernel(2, 75, 0, 7),
        kernel(4, 120, 0, 3),
        kernel(8, 192, 112, 1),
    ];
    let (pack, _, _, _) =
        RingDecode::select_pack_chunk(8, 1, 512, &gfx1151, (65_535, 65_535), &strix_packs)?;
    assert_eq!(pack, 4);

    let sm89 = make_info(
        crate::backend::setup::DeviceArchitecture::Cuda(89),
        128,
        49_152,
        102_400,
    );
    let cuda_packs = [
        kernel(1, 56, 0, 8),
        kernel(2, 64, 0, 8),
        kernel(4, 128, 0, 4),
        kernel(8, 180, 0, 2),
    ];
    let (pack, _, _, _) =
        RingDecode::select_pack_chunk(64, 8, 1024, &sm89, (65_535, 65_535), &cuda_packs)?;
    assert_eq!(pack, 8);
    let (pack_small, _, _, _) =
        RingDecode::select_pack_chunk(8, 1, 512, &sm89, (65_535, 65_535), &cuda_packs)?;
    assert_eq!(pack_small, 1);

    let smem_overflow = [
        kernel(1, 56, 0, 8),
        kernel(2, 64, 0, 8),
        kernel(4, 128, 0, 4),
        (
            8,
            KernelResources {
                registers: 180,
                local_bytes: 0,
                static_shared_bytes: 16_384,
                dynamic_shared_bytes: 8 * 4640,
                max_threads_per_block: 1024,
                resident_blocks: 0,
            },
        ),
    ];
    let (pack, _, _, _) =
        RingDecode::select_pack_chunk(64, 8, 1024, &sm89, (65_535, 65_535), &smem_overflow)?;
    assert_eq!(pack, 4);

    let all_spill = [kernel(1, 64, 16, 4), kernel(2, 96, 32, 2)];
    let err = RingDecode::select_pack_chunk(8, 4, 512, &gfx1151, (65_535, 65_535), &all_spill)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("pack=1") && err.contains("local=16") && err.contains("pack=2"),
        "unexpected error: {err}"
    );
    Ok(())
}

#[test]
fn derived_occupancy_floor_tracks_sm_shared_memory() {
    let make_info = |sm, sm_shared_bytes| DeviceInfo {
        name: String::new(),
        arch: crate::backend::setup::DeviceArchitecture::Cuda(sm),
        sms: 40,
        l2_bytes: 0,
        warp: 32,
        max_threads: 1024,
        shared_bytes: 49_152,
        sm_shared_bytes,
        cooperative: true,
        optin_shared_bytes: sm_shared_bytes,
        clock_khz: 1_000_000,
        memory_bytes_per_second: 1.0,
    };
    let d96 =
        |shared: u32, registers: i32, local_bytes: i32, resident_blocks: usize| KernelResources {
            registers,
            local_bytes,
            static_shared_bytes: 0,
            dynamic_shared_bytes: shared,
            max_threads_per_block: 1024,
            resident_blocks,
        };
    let sm75 = make_info(75, 65_536);
    assert_eq!(sm75.derived_min_blocks(2, 36_864), 1);
    assert_eq!(sm75.derived_min_blocks(2, 49_152), 1);
    assert!(d96(36_864, 135, 0, 1).fits(&sm75, 128, 2));
    assert!(d96(49_152, 198, 0, 1).fits(&sm75, 128, 2));
    assert!(!d96(36_864, 135, 8, 1).fits(&sm75, 128, 2));
    assert!(!d96(49_152, 198, 0, 0).fits(&sm75, 128, 2));

    for (sm, sm_shared) in [(89, 102_400), (80, 167_936), (90, 233_472)] {
        let info = make_info(sm, sm_shared);
        assert_eq!(info.derived_min_blocks(2, 36_864), 2);
        assert_eq!(info.derived_min_blocks(2, 49_152), 2);
        assert!(!d96(36_864, 135, 0, 1).fits(&info, 128, 2));
        assert!(!d96(49_152, 179, 0, 1).fits(&info, 128, 2));
        assert!(d96(36_864, 135, 0, 2).fits(&info, 128, 2));
        assert!(d96(49_152, 179, 0, 2).fits(&info, 128, 2));
    }
}
