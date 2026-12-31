use super::*;

#[test]
fn long_buckets_cover_capacity_and_growth() -> Result<()> {
    for (capacity, expected) in [
        (2048, 0),
        (2049, 1),
        (16384, 1),
        (16385, 2),
        (33024, 2),
        (66048, 3),
        (131072, 4),
    ] {
        assert_eq!(attention_bucket(capacity)?, expected);
    }
    assert!(attention_bucket(0).is_err());
    assert!(attention_bucket(131073).is_err());
    assert!(attention_lengths(7, 8).is_err());
    for capacity in [257, 131072] {
        for rows in [0, 7] {
            let lengths = attention_lengths(capacity, rows)?;
            assert!(lengths.iter().all(|&length| length + rows <= capacity));
            assert_eq!(
                lengths[0],
                ATTENTION_LENGTHS[attention_bucket(capacity)?].min(capacity - rows)
            );
            assert!(lengths.windows(2).all(|pair| pair[0] <= pair[1]));
        }
    }
    for length in ATTENTION_LENGTHS {
        assert!(length + 256 + 64 <= 131072);
    }
    for capacity in [66048usize, 131072] {
        assert!(capacity * 128 < i32::MAX as usize);
        for &chunk in attention_chunks(attention_bucket(capacity)?) {
            assert!((2 * capacity.div_ceil(chunk) + 256) * 4 <= 49152);
        }
    }
    Ok(())
}

#[test]
fn merge_threads_must_be_a_power_of_two() -> Result<()> {
    let c: Config = serde_json::from_value(serde_json::json!({
        "model_type": "llama", "hidden_size": 2048, "intermediate_size": 8192,
        "num_hidden_layers": 1, "num_attention_heads": 16, "num_key_value_heads": 2,
        "head_dim": 128, "vocab_size": 1024, "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "rope_scaling": null,
        "hidden_act": "silu", "tie_word_embeddings": false, "torch_dtype": "bfloat16",
        "eos_token_id": [1]
    }))?;
    let info = DeviceInfo {
        name: String::new(),
        arch: DeviceArchitecture::Cuda(89),
        sms: 128,
        l2_bytes: 72 << 20,
        warp: 32,
        max_threads: 1024,
        shared_bytes: 48 << 10,
        sm_shared_bytes: 100 << 10,
        cooperative: true,
        optin_shared_bytes: 99 << 10,
        clock_khz: 2_520_000,
        memory_bytes_per_second: 1_008_096_000_000.0,
    };
    for (merge_threads, valid) in [(128, true), (1024, true), (384, false)] {
        let plan = AttentionPlan {
            chunk: 512,
            qpack: 2,
            threads: 128,
            merge_threads,
        };
        let selected = Setup::select(info.clone(), &c, 2048, |_, _| {
            Ok((
                plan,
                Selection::Calibrated {
                    key: CacheKey {
                        device_uuid: String::new(),
                        driver_version: String::new(),
                        binary_version: String::new(),
                        cublaslt_version: 130201,
                    },
                    cached: true,
                },
            ))
        });
        assert_eq!(selected.is_ok(), valid, "merge_threads={merge_threads}");
    }
    Ok(())
}

#[test]
fn sm75_published_bf16_selects_fp16_operands() {
    let info89 = DeviceInfo {
        name: String::new(),
        arch: DeviceArchitecture::Cuda(89),
        sms: 128,
        l2_bytes: 72 << 20,
        warp: 32,
        max_threads: 1024,
        shared_bytes: 48 << 10,
        sm_shared_bytes: 100 << 10,
        cooperative: true,
        optin_shared_bytes: 99 << 10,
        clock_khz: 2_520_000,
        memory_bytes_per_second: 1_008_096_000_000.0,
    };
    let mut info75 = info89.clone();
    info75.arch = DeviceArchitecture::Cuda(75);
    let mut info70 = info89.clone();
    info70.arch = DeviceArchitecture::Cuda(70);
    let mut info80 = info89.clone();
    info80.arch = DeviceArchitecture::Cuda(80);
    let mut hip = info89.clone();
    hip.arch = DeviceArchitecture::Hip("gfx1100".into());
    let mut warp64 = info89.clone();
    warp64.warp = 64;

    assert!(info75.require_cuda_tensor_ops("gemm_skinny").is_ok());
    assert!(info70.require_cuda_tensor_ops("gemm_skinny").is_err());
    assert!(warp64.require_cuda_tensor_ops("gemm_skinny").is_err());
    assert!(hip.require_cuda_tensor_ops("gemm_skinny").is_err());
    assert!(info89.require_cuda_tensor_ops("gemm_skinny").is_ok());

    #[cfg(feature = "cuda")]
    {
        use crate::backend::gpu::ops::blas::cuda::LtOperand;
        assert_eq!(info75.arch.published_bf16_lt(), LtOperand::F16);
        assert_eq!(info80.arch.published_bf16_lt(), LtOperand::Bf16);
        assert_eq!(hip.arch.published_bf16_lt(), LtOperand::Bf16);
    }
    assert!(info75.arch.fp16_stored_half());
    assert!(!info80.arch.fp16_stored_half());
    assert!(!hip.arch.fp16_stored_half());

    #[cfg(feature = "cuda")]
    {
        use crate::backend::gpu::ops::attention::flash::{
            IMAGE_D128_Q128_SMEM_BYTES, IMAGE_D128_RESIDUAL, IMAGE_D128_SINGLE_PV,
            VAE_D64_SINGLE_PV, VAE_D64_SINGLE_PV_Q128, VAE_D64_WINDOWS,
        };
        assert_eq!(info75.arch.image_d128_full_symbol(), IMAGE_D128_SINGLE_PV);
        assert_eq!(info70.arch.image_d128_full_symbol(), IMAGE_D128_RESIDUAL);
        assert_eq!(hip.arch.image_d128_full_symbol(), IMAGE_D128_RESIDUAL);

        assert_eq!(info75.arch.vae_d64_window_symbol(true), VAE_D64_SINGLE_PV);
        assert_eq!(info75.arch.vae_d64_window_symbol(false), VAE_D64_WINDOWS);
        assert_eq!(info70.arch.vae_d64_window_symbol(true), VAE_D64_WINDOWS);
        assert_eq!(hip.arch.vae_d64_window_symbol(true), VAE_D64_WINDOWS);
        for sm in [80, 120, 121] {
            assert_eq!(
                DeviceArchitecture::Cuda(sm).vae_d64_window_plan(true, 1797, 101_376),
                (VAE_D64_SINGLE_PV_Q128, 128, 32_768)
            );
        }
        assert_eq!(
            info80.arch.vae_d64_window_plan(true, 64, 101_376),
            (VAE_D64_SINGLE_PV, 64, 24_576)
        );
        assert_eq!(
            info80.arch.vae_d64_window_plan(true, 1797, 32_768),
            (VAE_D64_SINGLE_PV, 64, 24_576)
        );
        assert_eq!(
            info80.arch.vae_d64_window_plan(false, 1797, 101_376),
            (VAE_D64_WINDOWS, 64, 24_576)
        );
        assert_eq!(
            info89.arch.vae_d64_window_plan(true, 1797, 101_376),
            (VAE_D64_SINGLE_PV, 64, 24_576)
        );
        assert_eq!(
            info70.arch.vae_d64_window_plan(true, 1797, 65_536),
            (VAE_D64_WINDOWS, 64, 24_576)
        );
        assert_eq!(
            hip.arch.vae_d64_window_plan(true, 1797, 65_536),
            (VAE_D64_WINDOWS, 64, 24_576)
        );

        let arch90 = DeviceArchitecture::Cuda(90);
        assert!(arch90.hopper(232_448).d128_eligible());
        assert!(!arch90.hopper(166_912).d128_eligible());
        assert!(!info89.arch.hopper(232_448).d128_eligible());
        assert!(arch90.hopper(232_448).d64_windows(true, 1797));
        assert!(!arch90.hopper(232_448).d64_windows(false, 1797));
        assert!(!arch90.hopper(232_448).d64_windows(true, 64));
        assert!(!arch90.hopper(101_376).d64_windows(true, 1797));
        assert!(!info89.arch.hopper(232_448).d64_windows(true, 1797));
        assert!(arch90.hopper(196_736).d256_eligible());
        assert!(!arch90.hopper(196_735).d256_eligible());
        assert!(!info89.arch.hopper(232_448).d256_eligible());
        assert!(arch90.hopper(213_120).d512_eligible());
        assert!(!arch90.hopper(213_119).d512_eligible());
        assert!(!info89.arch.hopper(232_448).d512_eligible());

        assert!(
            info80
                .arch
                .image_d128_q128_eligible(IMAGE_D128_Q128_SMEM_BYTES as usize)
        );
        assert!(
            !info80
                .arch
                .image_d128_q128_eligible(IMAGE_D128_Q128_SMEM_BYTES as usize - 1)
        );
        assert!(!info89.arch.image_d128_q128_eligible(232_448));
        assert!(!hip.arch.image_d128_q128_eligible(232_448));
        assert!(!DeviceArchitecture::Tpu("TPU v6e".into()).image_d128_q128_eligible(232_448));
    }

    use crate::models::minimax_h3::{
        DECODER_F32_NARROW_BF16, DECODER_F32_NARROW_FP16, DecoderNarrow, decoder_weight_is_raw_f32,
    };
    let narrow = "decoder.mid_block.resnets.0.conv1.weight";
    let raw = "decoder.transformer_blocks.0.norm1.weight";
    assert!(!decoder_weight_is_raw_f32(narrow));
    assert!(decoder_weight_is_raw_f32(raw));
    assert_eq!(
        info75.arch.decoder_weight_narrow(narrow),
        DecoderNarrow::F32ToFp16
    );
    assert_eq!(
        info89.arch.decoder_weight_narrow(narrow),
        DecoderNarrow::F32ToBf16
    );
    assert_eq!(
        hip.arch.decoder_weight_narrow(narrow),
        DecoderNarrow::F32ToBf16
    );
    assert_eq!(
        info75.arch.decoder_weight_narrow(raw),
        DecoderNarrow::RawF32
    );
    assert_eq!(
        info89.arch.decoder_weight_narrow(raw),
        DecoderNarrow::RawF32
    );
    assert_eq!(
        info75.arch.decoder_f32_narrow_symbol(),
        DECODER_F32_NARROW_FP16
    );
    assert_eq!(
        info89.arch.decoder_f32_narrow_symbol(),
        DECODER_F32_NARROW_BF16
    );
    assert_eq!(
        hip.arch.decoder_f32_narrow_symbol(),
        DECODER_F32_NARROW_BF16
    );

    assert!(crate::plan::gdn::GdnPolicy::for_device(&info75).cw_p2_for_step(5));
    assert!(crate::plan::gdn::GdnPolicy::for_device(&info89).cw_p2_for_step(5));
}

#[test]
fn tpu_architecture_serde_roundtrips_without_colliding_with_hip_or_cuda() -> Result<()> {
    let cuda = DeviceArchitecture::Cuda(89);
    let hip = DeviceArchitecture::Hip("gfx1100".into());
    let tpu = DeviceArchitecture::Tpu("TPU v5 lite".into());
    assert_eq!(serde_json::to_string(&cuda)?, "89");
    assert_eq!(serde_json::to_string(&hip)?, "\"gfx1100\"");
    let tpu_json = serde_json::to_string(&tpu)?;
    assert_eq!(serde_json::from_str::<DeviceArchitecture>(&tpu_json)?, tpu);
    assert_eq!(serde_json::from_str::<DeviceArchitecture>("89")?, cuda);
    assert_eq!(
        serde_json::from_str::<DeviceArchitecture>("\"gfx1100\"")?,
        hip
    );
    let tpu_info = DeviceInfo {
        name: "TPU v5 lite".into(),
        arch: tpu,
        sms: 1,
        l2_bytes: 0,
        warp: 128,
        max_threads: 1,
        shared_bytes: 0,
        sm_shared_bytes: 0,
        cooperative: false,
        optin_shared_bytes: 0,
        clock_khz: 0,
        memory_bytes_per_second: 0.0,
    };
    assert!(tpu_info.require_cuda_tensor_ops("convrot").is_err());
    Ok(())
}

#[test]
fn peak_tensor_ops_matches_supported_tables_and_rejects_unknown() -> Result<()> {
    let make = |arch: DeviceArchitecture, sms: usize, clock_khz: i32| DeviceInfo {
        name: String::new(),
        arch,
        sms,
        l2_bytes: 0,
        warp: 32,
        max_threads: 1024,
        shared_bytes: 49_152,
        sm_shared_bytes: 65_536,
        cooperative: true,
        optin_shared_bytes: 65_536,
        clock_khz,
        memory_bytes_per_second: 1.0e12,
    };
    let cases = [
        (DeviceArchitecture::Cuda(75), 40, 1_590_000, 512.0, 2048.0),
        (DeviceArchitecture::Cuda(80), 108, 1_410_000, 2048.0, 4096.0),
        (DeviceArchitecture::Cuda(86), 48, 1_560_000, 512.0, 2048.0),
        (DeviceArchitecture::Cuda(89), 128, 2_520_000, 512.0, 2048.0),
        (DeviceArchitecture::Cuda(90), 132, 1_830_000, 4096.0, 8192.0),
        (DeviceArchitecture::Cuda(120), 170, 2_410_000, 512.0, 2048.0),
        (DeviceArchitecture::Cuda(121), 48, 2_418_000, 1024.0, 2048.0),
        (
            DeviceArchitecture::Hip("gfx1100".into()),
            96,
            2_500_000,
            512.0,
            512.0,
        ),
        (
            DeviceArchitecture::Hip("gfx1201".into()),
            64,
            2_970_000,
            1024.0,
            2048.0,
        ),
    ];
    for (arch, sms, clock_khz, bf16_rate, int8_rate) in cases {
        let info = make(arch, sms, clock_khz);
        let hz = f64::from(clock_khz) * 1000.0;
        assert!(
            (info.peak_tensor_ops_per_second(false)? - (sms as f64) * bf16_rate * hz).abs() < 1.0
        );
        assert!(
            (info.peak_tensor_ops_per_second(true)? - (sms as f64) * int8_rate * hz).abs() < 1.0
        );
    }
    let server = "NVIDIA RTX PRO 6000 Blackwell Server Edition";
    let workstation = "NVIDIA RTX PRO 6000 Blackwell Workstation Edition";
    let max_q = "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition";
    let other_pro = "NVIDIA RTX PRO 5000 Blackwell";
    for (name, sm, sms, clock_khz, dense, int8) in [
        ("Tesla T4", 75, 40, 1_590_000, 65.1, 130.3),
        ("NVIDIA T4", 75, 40, 1_590_000, 65.1, 130.3),
        ("NVIDIA L4", 89, 58, 2_040_000, 121.2, 242.3),
        ("NVIDIA RTX A4000", 86, 48, 1_560_000, 76.7, 153.4),
        ("NVIDIA GeForce RTX 2080", 75, 46, 1_710_000, 40.3, 161.1),
        ("NVIDIA GeForce RTX 3070", 86, 46, 1_725_000, 40.6, 162.5),
        (server, 120, 188, 2_430_000, 467.8, 935.6),
        (workstation, 120, 188, 2_617_000, 503.8, 1007.6),
        (max_q, 120, 188, 2_280_000, 438.9, 877.9),
        ("NVIDIA GeForce RTX 5090", 120, 170, 2_407_000, 209.5, 838.0),
        ("NVIDIA GeForce RTX 4090", 89, 128, 2_520_000, 165.2, 660.6),
        // Only the device name differs from the Server Edition case.
        (other_pro, 120, 188, 2_430_000, 233.9, 935.6),
        // GB10: 48 SMs at 2418 MHz are 118.8 dense TOPS and 237.7 INT8 TOPS.
        ("NVIDIA GB10", 121, 48, 2_418_000, 118.8, 237.7),
    ] {
        let mut info = make(DeviceArchitecture::Cuda(sm), sms, clock_khz);
        info.name = name.into();
        for (use_int8, expected) in [(false, dense), (true, int8)] {
            let tops = info.peak_tensor_ops_per_second(use_int8)? / 1e12;
            assert!(
                (tops - expected).abs() < 0.05,
                "{name} int8={use_int8} expected {expected} TOPS, got {tops}"
            );
        }
    }
    assert!(
        make(DeviceArchitecture::Cuda(70), 80, 1_530_000)
            .peak_tensor_ops_per_second(false)
            .is_err()
    );
    assert!(
        make(DeviceArchitecture::Hip("gfx90a".into()), 104, 1_700_000)
            .peak_tensor_ops_per_second(false)
            .is_err()
    );
    assert!(
        make(DeviceArchitecture::Cuda(89), 128, 0)
            .peak_tensor_ops_per_second(false)
            .is_err()
    );
    Ok(())
}

#[test]
fn one_pool_needs_an_integrated_device_with_pageable_access_and_equal_totals() -> Result<()> {
    let gib = 1u64 << 30;
    // A discrete device stops at INTEGRATED = 0: its totals are never compared.
    assert!(!unified_pool_from(
        (false, false, false),
        (24 * gib, 64 * gib)
    )?);
    // GB10: cuDeviceTotalMem and MemTotal are both 129453047808 B.
    assert!(unified_pool_from(
        (true, true, true),
        (129_453_047_808, 129_453_047_808)
    )?);
    for (pageable_access, host_page_tables) in [(false, true), (true, false)] {
        assert!(
            unified_pool_from(
                (true, pageable_access, host_page_tables),
                (129_453_047_808, 129_453_047_808),
            )
            .is_err()
        );
    }
    // Equal within a sixteenth.
    assert!(unified_pool_from(
        (true, true, true),
        (120 * gib, 128 * gib)
    )?);
    assert!(unified_pool_from((true, true, true), (119 * gib, 128 * gib)).is_err());
    // RTX 4090: 10501 MHz on 384 bits. GB10: 8533 MHz on 256 bits, its LPDDR5X data rate.
    assert_eq!(
        memory_bytes_per_second((10_501_000, 384), false)?,
        1_008_096_000_000.0
    );
    assert_eq!(
        memory_bytes_per_second((8_533_000, 256), true)?,
        273_056_000_000.0
    );
    assert_eq!(
        memory_bytes_per_second((8_533_000, 256), false)?,
        546_112_000_000.0
    );
    assert!(memory_bytes_per_second((0, 256), false).is_err());
    assert!(memory_bytes_per_second((8_533_000, 0), true).is_err());
    assert!(memory_bytes_per_second((-1, 256), false).is_err());
    assert!(memory_bytes_per_second((2_500_000, -8), false).is_err());
    for (clock_khz, bus_bits) in [
        (2_500_000, 384),
        (4_000_000, 256),
        (10_501_000, 384),
        (1_750_000, 192),
    ] {
        let legacy = 2.0 * f64::from(clock_khz) * 1000.0 * f64::from(bus_bits) / 8.0;
        assert_eq!(
            memory_bytes_per_second((clock_khz, bus_bits), false)?.to_bits(),
            legacy.to_bits()
        );
    }
    Ok(())
}

#[test]
fn hip_pool_needs_an_integrated_device_with_registration() -> Result<()> {
    let gib = 1u64 << 30;
    // A discrete HIP device stops at INTEGRATED = 0: its pool total is never compared.
    assert!(!apu_pool_from((0, 1), (48 * gib, 64 * gib))?);
    assert!(!apu_pool_from((0, 0), (96 * gib, 64 * gib))?);
    // gfx1151 dynamic UMA: hipMemGetInfo total 103079215104 B, MemTotal 131011128 kB.
    assert!(apu_pool_from(
        (1, 1),
        (103_079_215_104, 131_011_128 * 1024)
    )?);
    // gfx1151 fixed VRAM carveout: GTT pool 128849018880 B above MemTotal 65467004 kB.
    assert!(apu_pool_from((1, 1), (128_849_018_880, 65_467_004 * 1024))?);
    assert!(apu_pool_from((1, 0), (103_079_215_104, 131_011_128 * 1024)).is_err());
    assert!(apu_pool_from((1, 1), (0, 64 * gib)).is_err());
    assert!(apu_pool_from((1, 1), (96 * gib, 0)).is_err());
    Ok(())
}

#[test]
fn hip_pool_memory_counts_one_physical_memory() -> Result<()> {
    let gib = 1usize << 30;
    // Pool free above host available: the device reaches what the host can give.
    assert_eq!(
        apu_pool_memory(
            (90 * gib, 96 * gib),
            ((80 * gib) as u64, (125 * gib) as u64)
        )?,
        (80 * gib, 96 * gib, 0)
    );
    // Host available above pool free: the device reaches the free part of its pool.
    assert_eq!(
        apu_pool_memory(
            (90 * gib, 96 * gib),
            ((120 * gib) as u64, (125 * gib) as u64)
        )?,
        (90 * gib, 96 * gib, 0)
    );
    // GTT pool above host MemTotal: total clamps to MemTotal, free takes min(pool_free, host_available).
    let host_total = 65_467_004u64 * 1024;
    let host_avail = 64_972_402_688u64;
    let pool_free = 64_371_691_520usize;
    let pool_total = 128_849_018_880usize;
    assert_eq!(
        apu_pool_memory((pool_free, pool_total), (host_avail, host_total))?,
        (pool_free, host_total as usize, 0)
    );
    assert_eq!(
        apu_pool_memory((pool_free, pool_total), (40 * gib as u64, host_total))?,
        (40 * gib, host_total as usize, 0)
    );
    assert!(
        apu_pool_memory(
            (97 * gib, 96 * gib),
            ((120 * gib) as u64, (125 * gib) as u64)
        )
        .is_err()
    );
    assert!(apu_pool_memory((0, 0), ((40 * gib) as u64, (64 * gib) as u64)).is_err());
    assert!(apu_pool_memory((0, 96 * gib), (0, 0)).is_err());
    Ok(())
}

/// A cgroup v2 layout under a root of its own: the process sits in one scope under the user
/// slice of the real uid (the principal `memory_available` credits the driver pool on).
fn scope_memory_root(name: &str) -> Result<(std::path::PathBuf, std::path::PathBuf, String)> {
    let root = std::env::temp_dir().join(format!("ff-scope-memory-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let group = format!(
        "/user.slice/user-{}.slice/user-{}.service/app.slice/run-7.scope",
        unsafe { libc::geteuid() },
        unsafe { libc::geteuid() }
    );
    let cgroup = root
        .join("sys/fs/cgroup")
        .join(group.trim_start_matches('/'));
    std::fs::create_dir_all(root.join("proc/self"))?;
    std::fs::create_dir_all(root.join("proc/driver/nvidia"))?;
    std::fs::create_dir_all(&cgroup)?;
    std::fs::write(root.join("proc/self/cgroup"), format!("0::{group}\n"))?;
    std::fs::write(
        root.join("proc/self/mountinfo"),
        "29 24 0:26 / /sys/fs/cgroup rw,nosuid,nodev,relatime shared:4 - cgroup2 cgroup2 rw,nsdelegate,memory_recursiveprot\n",
    )?;
    std::fs::write(
        root.join("proc/self/limits"),
        "Limit                     Soft Limit           Hard Limit           Units     \nMax resident set          unlimited            unlimited            bytes     \n",
    )?;
    std::fs::write(
        root.join("proc/driver/nvidia/params"),
        "EnableSystemMemoryPools: 529\n",
    )?;
    Ok((root, cgroup, group))
}

/// Write the scope's `memory.stat` from its buckets, and `memory.current` as their sum. Every
/// key the driver-pool credit subtracts from `kernel` is present.
fn scope_stat(cgroup: &std::path::Path, anon: u64, kernel: u64) -> Result<()> {
    let file = 180_523_008u64;
    let shmem = 44_236_800u64;
    let slab = 1_184_424u64;
    let pagetables = 29_458_432u64;
    std::fs::write(
        cgroup.join("memory.stat"),
        format!(
            "anon {anon}\nfile {file}\nfile_mapped 149282816\nfile_dirty 0\nshmem {shmem}\nkernel {kernel}\nslab {slab}\npagetables {pagetables}\nsec_pagetables 0\nkernel_stack 0\npercpu 0\nvmalloc 0\nsock 0\nunevictable 0\n"
        ),
    )?;
    std::fs::write(
        cgroup.join("memory.current"),
        format!("{}\n", anon + file + kernel + slab + pagetables),
    )?;
    Ok(())
}

#[test]
fn resident_headroom_credits_the_driver_pool_only_where_the_budget_does() -> Result<()> {
    const FLOOR: u64 = 4 << 30;
    const MAX: u64 = 51_539_607_552;
    let (root, cgroup, _) = scope_memory_root("headroom")?;
    std::fs::write(cgroup.join("memory.max"), format!("{MAX}\n"))?;
    // The physical pool is not the binding term in either case.
    std::fs::write(
        root.join("proc/meminfo"),
        "MemTotal:       126418764 kB\nMemAvailable:   100000000 kB\nKReclaimable:   60000000 kB\nSReclaimable:    1400000 kB\n",
    )?;
    let cgroup_path = cgroup.clone();
    let root_path = root.clone();
    let old = |anon: u64, kernel: u64| -> Result<u64> {
        scope_stat(&cgroup_path, anon, kernel)?;
        host_memory(&root_path)
    };
    let new = |anon: u64, kernel: u64| -> Result<u64> {
        scope_stat(&cgroup_path, anon, kernel)?;
        resident_headroom(&root_path, true)
    };

    // The driver's pages charged to this scope: 17.3 GB of kernel memory the budget credits back.
    let anon = 29_641_764_184;
    let kernel = 18_601_738_240;
    let old_reading = old(anon, kernel)?;
    let new_reading = new(anon, kernel)?;
    assert_eq!(old_reading, 3_221_225_472);
    assert!(old_reading < FLOOR, "old reading {old_reading}");
    assert_eq!(new_reading, 20_492_344_179);
    assert!(new_reading >= FLOOR, "new reading {new_reading}");
    assert_eq!(new_reading - old_reading, 17_271_118_707);

    // Real exhaustion with no driver-pool charge in the scope: both readings refuse.
    let anon = MAX - 44_236_800 - 1_184_424 - 29_458_432 - 3_221_225_472;
    assert_eq!(old(anon, 0)?, 3_221_225_472);
    assert_eq!(new(anon, 0)?, 3_221_225_472);
    assert!(new(anon, 0)? < FLOOR);

    // Two pools: the reading is host_memory, whatever the scope holds.
    std::fs::write(cgroup.join("memory.max"), format!("{MAX}\n"))?;
    let two_pool = resident_headroom(&root, false)?;
    assert_eq!(two_pool, host_memory(&root)?);

    std::fs::remove_dir_all(&root)?;
    Ok(())
}
