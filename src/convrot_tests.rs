use super::plan::{
    ProductKernel, RotatePlan, SM90_CONVROT_SMEM_BYTES, SM90_CONVROT_SYMBOL, ensure_group,
    gate_up_products, m_fast_stage, n_fast_swizzle_stage, qkv_product_eligible, select_rotate_plan,
    sm90_convrot_eligible,
};
use super::{hadamard, int8_product, linear};
use crate::backend::tma::u8_matrix_geometry;
use anyhow::{Result, ensure};
use half::bf16;

#[test]
fn sm90_wgmma_tma_plan_and_geometry() -> Result<()> {
    use crate::backend::setup::DeviceArchitecture::{Cuda, Hip, Tpu};
    assert_eq!(SM90_CONVROT_SYMBOL, "convrot_product_sm90_wgmma");
    assert_eq!(SM90_CONVROT_SMEM_BYTES, 196_736);
    assert!(sm90_convrot_eligible(&Cuda(90), 232_448));
    assert!(sm90_convrot_eligible(&Cuda(90), 196_736));
    assert!(!sm90_convrot_eligible(&Cuda(90), 166_912));
    assert!(!sm90_convrot_eligible(&Cuda(89), 232_448));
    assert!(!sm90_convrot_eligible(&Cuda(80), 232_448));
    assert!(!sm90_convrot_eligible(&Cuda(120), 232_448));
    assert!(!sm90_convrot_eligible(&Hip("gfx1100".into()), 232_448));
    assert!(!sm90_convrot_eligible(&Tpu("v6e".into()), 232_448));

    assert_eq!(
        u8_matrix_geometry(0x1000, 5_376, 37_717, 128)?,
        ([5_376, 37_717], [5_376], [128, 128])
    );
    assert_eq!(
        u8_matrix_geometry(0x2000, 5_376, 28_672, 256)?,
        ([5_376, 28_672], [5_376], [128, 256])
    );
    assert_eq!(
        u8_matrix_geometry(0x3000, 14_336, 5_376, 256)?,
        ([14_336, 5_376], [14_336], [128, 256])
    );
    // K=64 < boxDim[0]=128 and odd N=257 satisfy cuda.h cuTensorMapEncodeTiled preconditions.
    assert_eq!(
        u8_matrix_geometry(0x4000, 64, 257, 256)?,
        ([64, 257], [64], [128, 256])
    );
    assert!(u8_matrix_geometry(0, 5_376, 64, 128).is_err());
    assert!(u8_matrix_geometry(0x1008, 5_376, 64, 128).is_err());
    assert!(u8_matrix_geometry(0x1000, 24, 64, 128).is_err());
    assert!(u8_matrix_geometry(0x1000, 0, 64, 128).is_err());
    assert!(u8_matrix_geometry(0x1000, 64, 0, 128).is_err());
    assert!(u8_matrix_geometry(0x1000, 64, 64, 64).is_err());

    #[cfg(feature = "cuda")]
    {
        use anyhow::Context;
        assert_eq!(
            std::mem::size_of::<crate::backend::tma::TensorMapArg>(),
            128
        );
        assert!(std::mem::align_of::<crate::backend::tma::TensorMapArg>() >= 64);
        if crate::backend::cuda::cubin::arches().contains(&90) {
            let bytes = crate::backend::cuda::cubin::bytes("convrot_sm90", 90)
                .context("convrot_sm90 sm_90 cubin missing")?;
            assert_eq!(&bytes[..4], b"\x7fELF");
        }
        if crate::backend::cuda::cubin::arches().contains(&89) {
            assert!(crate::backend::cuda::cubin::bytes("convrot_sm90", 89).is_none());
        }
    }
    Ok(())
}

/// Same product with the rotation omitted: the bf16 activation is quantized directly.
fn linear_omitting_rotation(
    x: &[f32],
    k: usize,
    qweight: &[i8],
    n: usize,
    wscale: &[f32],
) -> Result<Vec<bf16>> {
    ensure!(
        k > 0 && x.len().is_multiple_of(k),
        "convrot activation shape"
    );
    let rows = x.len() / k;
    let mut codes = vec![0i8; rows * k];
    let mut scales = vec![0.0f32; rows];
    for row in 0..rows {
        let src = &x[row * k..(row + 1) * k];
        let xr: Vec<bf16> = src.iter().copied().map(bf16::from_f32).collect();
        let mut peak = 0.0f32;
        for value in &xr {
            peak = peak.max(value.to_f32().abs());
        }
        let scale = peak.max(1e-12) / 127.0;
        scales[row] = scale;
        for (i, value) in xr.iter().enumerate() {
            let quantized = (value.to_f32() / scale)
                .round_ties_even()
                .clamp(-127.0, 127.0);
            codes[row * k + i] = quantized as i8;
        }
    }
    int8_product(&codes, &scales, k, qweight, n, wscale)
}

#[test]
fn fwht_rotate_plan_derives_register_and_shared_across_gpu_classes() -> Result<()> {
    let sm89 = mock_device_info(89, 128, 72 << 20, 101_376);
    let sm80 = mock_device_info(80, 108, 40 << 20, 166_912);
    let sm90 = mock_device_info(90, 132, 50 << 20, 232_448);
    let sm75 = mock_device_info(75, 40, 6 << 20, 65_536);
    let sm120 = mock_device_info(120, 188, 128 << 20, 101_376);
    let gfx1100 = mock_hip_device_info("gfx1100", 48, 6 << 20, 65_536);

    // sm89 / sm120 (48 warps/SM): K=5376 -> c=1 (21 warps, 2 CTAs); K=7168 -> c=2 (14 warps, 3 CTAs);
    // K=14336 -> c=4 (14 warps, 2 CTAs beats 1 CTA at c=2; falls to c=2 if c=4 spills).
    for info in [&sm89, &sm120] {
        assert_eq!(
            select_rotate_plan(
                info,
                5376,
                256,
                &[(1, 672, 0, 2), (2, 352, 0, 4), (4, 192, 0, 6)]
            )?,
            RotatePlan::Register {
                chunks_per_warp: 1,
                threads: 672
            }
        );
        assert_eq!(
            select_rotate_plan(
                info,
                7168,
                256,
                &[(1, 896, 0, 1), (2, 448, 0, 3), (4, 224, 0, 5)]
            )?,
            RotatePlan::Register {
                chunks_per_warp: 2,
                threads: 448
            }
        );
        assert_eq!(
            select_rotate_plan(info, 14336, 256, &[(2, 896, 0, 1), (4, 448, 0, 2)])?,
            RotatePlan::Register {
                chunks_per_warp: 4,
                threads: 448
            }
        );
        assert_eq!(
            select_rotate_plan(info, 14336, 256, &[(2, 896, 0, 1), (4, 448, 16, 2)])?,
            RotatePlan::Register {
                chunks_per_warp: 2,
                threads: 896
            }
        );
    }
    // sm80 / sm90 (64 warps/SM): K=5376 -> c=1 (3 CTAs); K=7168 -> c=1 (2 CTAs); K=14336 -> c=2 (2 CTAs).
    for info in [&sm80, &sm90] {
        assert_eq!(
            select_rotate_plan(info, 5376, 256, &[(1, 672, 0, 3), (2, 352, 0, 5)])?,
            RotatePlan::Register {
                chunks_per_warp: 1,
                threads: 672
            }
        );
        assert_eq!(
            select_rotate_plan(info, 7168, 256, &[(1, 896, 0, 2), (2, 448, 0, 4)])?,
            RotatePlan::Register {
                chunks_per_warp: 1,
                threads: 896
            }
        );
        assert_eq!(
            select_rotate_plan(info, 14336, 256, &[(2, 896, 0, 2), (4, 448, 0, 4)])?,
            RotatePlan::Register {
                chunks_per_warp: 2,
                threads: 896
            }
        );
    }
    // sm75 T4 (32 warps/SM): prefers 2 CTAs/SM over 1 CTA/SM at equal parallel chunks.
    assert_eq!(
        select_rotate_plan(&sm75, 5376, 256, &[(1, 672, 0, 1), (2, 352, 0, 2)])?,
        RotatePlan::Register {
            chunks_per_warp: 2,
            threads: 352
        }
    );
    // gfx1100 wave32: register-resident plan derived identically.
    assert_eq!(
        select_rotate_plan(&gfx1100, 7168, 256, &[(1, 896, 0, 1), (2, 448, 0, 2)])?,
        RotatePlan::Register {
            chunks_per_warp: 2,
            threads: 448
        }
    );
    // group > 256 derives Shared smem path; K beyond register capacity derives Shared on H100 and errors on sm89.
    let smem_plan = select_rotate_plan(&sm89, 7168, 1024, &[])?;
    assert_eq!(
        smem_plan,
        RotatePlan::Shared {
            threads: 256,
            smem_bytes: 28_672
        }
    );
    assert_eq!(smem_plan.symbol_name(false), "convrot_fwht_quantize_smem");
    assert_eq!(
        smem_plan.symbol_name(true),
        "convrot_fwht_quantize_silu_smem"
    );
    for (c, plain, silu) in [
        (
            1u8,
            "convrot_fwht_quantize_1",
            "convrot_fwht_quantize_silu_1",
        ),
        (2, "convrot_fwht_quantize_2", "convrot_fwht_quantize_silu_2"),
        (4, "convrot_fwht_quantize_4", "convrot_fwht_quantize_silu_4"),
    ] {
        let p = RotatePlan::Register {
            chunks_per_warp: c,
            threads: 256,
        };
        assert_eq!(p.symbol_name(false), plain);
        assert_eq!(p.symbol_name(true), silu);
    }
    assert_eq!(
        select_rotate_plan(&sm90, 49_152, 256, &[])?,
        RotatePlan::Shared {
            threads: 512,
            smem_bytes: 196_608
        }
    );
    assert!(select_rotate_plan(&sm89, 49_152, 256, &[]).is_err());
    // Unsupported non-power-of-4 groups and non-multiple k error (no fallback).
    assert!(select_rotate_plan(&sm89, 5376, 128, &[]).is_err());
    assert!(select_rotate_plan(&sm89, 5376, 3, &[]).is_err());
    assert!(select_rotate_plan(&sm89, 5380, 256, &[]).is_err());
    ensure_group(256, sm75.optin_shared_bytes)?;
    ensure_group(1024, sm75.optin_shared_bytes)?;
    assert!(ensure_group(128, sm89.optin_shared_bytes).is_err());
    assert!(ensure_group(16_384, sm75.optin_shared_bytes).is_err());
    Ok(())
}

fn mock_device_info(
    sm: u32,
    sms: usize,
    l2_bytes: usize,
    optin_shared_bytes: usize,
) -> crate::backend::setup::DeviceInfo {
    crate::backend::setup::DeviceInfo {
        name: format!("mock-sm{sm}"),
        arch: crate::backend::setup::DeviceArchitecture::Cuda(sm),
        sms,
        l2_bytes,
        warp: 32,
        max_threads: 1024,
        shared_bytes: 49_152,
        sm_shared_bytes: 102_400,
        cooperative: true,
        optin_shared_bytes,
        clock_khz: 2_520_000,
        memory_bytes_per_second: 1.0e12,
    }
}

fn mock_hip_device_info(
    gfx: &str,
    sms: usize,
    l2_bytes: usize,
    optin_shared_bytes: usize,
) -> crate::backend::setup::DeviceInfo {
    crate::backend::setup::DeviceInfo {
        name: format!("mock-{gfx}"),
        arch: crate::backend::setup::DeviceArchitecture::Hip(gfx.to_owned()),
        sms,
        l2_bytes,
        warp: 32,
        max_threads: 1024,
        shared_bytes: 65_536,
        sm_shared_bytes: 65_536,
        cooperative: true,
        optin_shared_bytes,
        clock_khz: 2_500_000,
        memory_bytes_per_second: 8.64e11,
    }
}

#[test]
fn convrot_selectors_qualify_sm80_and_decline_sm86_by_resources() {
    use ProductKernel::{MFastLdsm, MFastStriped, NFast, NFastSwizzled};

    let a100 = mock_device_info(80, 108, 40 << 20, 166_912);
    let a4000 = mock_device_info(86, 48, 4 << 20, 101_376);
    let a4000_large_l2 = mock_device_info(86, 48, 40 << 20, 101_376);
    let rtx4090 = mock_device_info(89, 128, 72 << 20, 101_376);
    let rtx4090_low_smem = mock_device_info(89, 128, 72 << 20, 32_768);
    let l4 = mock_device_info(89, 58, 48 << 20, 101_376);
    let h100 = mock_device_info(90, 132, 50 << 20, 232_448);
    let g4 = mock_device_info(120, 188, 128 << 20, 101_376);
    let t4 = mock_device_info(75, 40, 40 << 20, 65_536);
    let t4_low_smem = mock_device_info(75, 40, 40 << 20, 32_768);
    let v100 = mock_device_info(70, 80, 6 << 20, 98_304);
    let gfx1100 = mock_hip_device_info("gfx1100", 48, 6 << 20, 65_536);
    let gfx1100_large_l2 = mock_hip_device_info("gfx1100", 48, 40 << 20, 65_536);
    let gfx1100_low_smem = mock_hip_device_info("gfx1100", 48, 40 << 20, 32_768);
    let gfx1030 = mock_hip_device_info("gfx1030", 48, 40 << 20, 65_536);

    assert_eq!(
        ProductKernel::NFast.symbol_name_for(&rtx4090.arch),
        "convrot_product"
    );
    assert_eq!(
        ProductKernel::NFastLdsm.symbol_name_for(&rtx4090.arch),
        "convrot_product_n_fast_ldsm"
    );
    for (stages, symbol, smem) in [
        (2u8, "convrot_product_m_fast_s2", 49_152u32),
        (3u8, "convrot_product_m_fast_s3", 73_728u32),
        (4u8, "convrot_product_m_fast_s4", 98_304u32),
    ] {
        let kernel = ProductKernel::MFastLdsm { stages };
        assert_eq!(kernel.symbol_name_for(&rtx4090.arch), symbol);
        assert_eq!(kernel.shared_mem_bytes(&rtx4090.arch), smem);
        assert_eq!(kernel.symbol_name_for(&a100.arch), symbol);
        assert_eq!(kernel.symbol_name_for(&h100.arch), symbol);
        assert_eq!(kernel.symbol_name_for(&g4.arch), symbol);
        assert_eq!(kernel.shared_mem_bytes(&g4.arch), smem);
    }
    let g4_one_barrier = ProductKernel::MFastStriped {
        tiles: 59,
        stripes: 5,
        one_barrier: true,
        stages: 2,
    };
    assert_eq!(
        g4_one_barrier.symbol_name_for(&g4.arch),
        "convrot_product_m_fast_one_barrier"
    );
    assert_eq!(g4_one_barrier.shared_mem_bytes(&g4.arch), 49_152);
    let g4_sm121 = mock_device_info(121, 188, 128 << 20, 101_376);
    let gb10 = mock_device_info(121, 48, 24 << 20, 101_376);
    assert_eq!(
        g4_one_barrier.symbol_name_for(&gb10.arch),
        "convrot_product_m_fast_one_barrier"
    );
    assert_eq!(g4_one_barrier.shared_mem_bytes(&gb10.arch), 49_152);
    assert_eq!(
        ProductKernel::MFastLdsm { stages: 2 }.symbol_name_for(&gfx1100.arch),
        "convrot_product_m_fast"
    );
    assert_eq!(
        ProductKernel::MFastLdsm { stages: 2 }.shared_mem_bytes(&gfx1100.arch),
        32_768
    );
    assert_eq!(
        ProductKernel::MFastLdsm { stages: 2 }.tile_dims(&gfx1100.arch),
        (128, 128)
    );
    for (stages, symbol, smem) in [
        (2u8, "convrot_product_n_fast_swizzled", 49_152u32),
        (3u8, "convrot_product_n_fast_swizzled_s3", 73_728u32),
        (4u8, "convrot_product_n_fast_swizzled_s4", 98_304u32),
    ] {
        let kernel = ProductKernel::NFastSwizzled { stages };
        assert_eq!(kernel.symbol_name_for(&rtx4090.arch), symbol);
        assert_eq!(kernel.shared_mem_bytes(&rtx4090.arch), smem);
        assert_eq!(kernel.shared_mem_bytes(&gfx1100.arch), 49_152);
        assert_eq!(kernel.tile_dims(&gfx1100.arch), (128, 256));
    }
    assert_eq!(ProductKernel::NFast.shared_mem_bytes(&rtx4090.arch), 61_440);
    assert_eq!(
        ProductKernel::NFastLdsm.shared_mem_bytes(&rtx4090.arch),
        61_440
    );
    assert_eq!(ProductKernel::NFast.shared_mem_bytes(&gfx1100.arch), 32_768);
    assert_eq!(
        ProductKernel::NFastLdsm.shared_mem_bytes(&gfx1100.arch),
        49_152
    );
    assert_eq!(ProductKernel::NFast.tile_dims(&gfx1100.arch), (128, 128));
    assert_eq!(
        ProductKernel::NFastLdsm.tile_dims(&gfx1100.arch),
        (128, 256)
    );

    assert!(qkv_product_eligible(&a100, 37_717, (5376, 7168)));
    assert!(!qkv_product_eligible(&a100, 16, (5376, 7168)));
    assert!(qkv_product_eligible(&a100, 37_717, (5376, 7169)));
    assert!(!qkv_product_eligible(&a4000, 37_717, (5376, 7168)));
    assert!(qkv_product_eligible(&a4000_large_l2, 37_717, (5376, 7168)));
    assert!(qkv_product_eligible(&rtx4090, 37_717, (5376, 7168)));
    assert!(qkv_product_eligible(&l4, 37_717, (5376, 7168)));
    assert!(qkv_product_eligible(&g4, 37_717, (5376, 7168)));
    assert!(!qkv_product_eligible(&t4, 37_717, (5376, 7168)));
    assert!(!qkv_product_eligible(&gfx1100, 37_717, (5376, 7168)));
    assert!(qkv_product_eligible(
        &gfx1100_large_l2,
        37_717,
        (5376, 7168)
    ));
    assert!(!qkv_product_eligible(
        &gfx1100_low_smem,
        37_717,
        (5376, 7168)
    ));
    assert!(!qkv_product_eligible(&gfx1030, 37_717, (5376, 7168)));
    let low_smem = mock_device_info(80, 108, 40 << 20, 49_152);
    assert!(!qkv_product_eligible(&low_smem, 37_717, (5376, 7168)));

    let optin_72k = mock_device_info(89, 128, 72 << 20, 73_728);
    for dims in [(5376, 7168), (7168, 5376), (14336, 5376)] {
        for info in [&a100, &a4000, &l4, &rtx4090, &h100, &g4] {
            assert_eq!(n_fast_swizzle_stage(info, 37_717, dims), Some(4));
        }
        assert_eq!(n_fast_swizzle_stage(&optin_72k, 37_717, dims), Some(3));
        assert_eq!(n_fast_swizzle_stage(&low_smem, 37_717, dims), Some(2));
        assert_eq!(n_fast_swizzle_stage(&rtx4090, 17, dims), Some(4));
        assert_eq!(n_fast_swizzle_stage(&rtx4090_low_smem, 37_717, dims), None);
        assert_eq!(n_fast_swizzle_stage(&t4, 37_717, dims), Some(2));
        assert_eq!(n_fast_swizzle_stage(&t4, 16, dims), None);
        assert_eq!(n_fast_swizzle_stage(&t4_low_smem, 37_717, dims), None);
        assert_eq!(n_fast_swizzle_stage(&v100, 37_717, dims), None);
        assert_eq!(n_fast_swizzle_stage(&gfx1100, 37_717, dims), None);
        assert_eq!(n_fast_swizzle_stage(&g4, 15, dims), None);
    }
    assert_eq!(
        n_fast_swizzle_stage(&rtx4090, 37_717, (5376 + 16, 7168)),
        None
    );

    for info in [&a100, &a4000, &l4, &rtx4090, &h100, &g4] {
        assert_eq!(m_fast_stage(info), Some(4));
    }
    assert_eq!(m_fast_stage(&optin_72k), Some(3));
    assert_eq!(m_fast_stage(&low_smem), Some(2));
    assert_eq!(m_fast_stage(&gfx1100), Some(2));
    assert_eq!(m_fast_stage(&gfx1100_low_smem), Some(2));
    assert_eq!(
        m_fast_stage(&mock_hip_device_info("gfx1100", 48, 40 << 20, 32_767)),
        None
    );
    assert_eq!(m_fast_stage(&rtx4090_low_smem), None);
    assert_eq!(m_fast_stage(&t4), None);
    assert_eq!(m_fast_stage(&gfx1030), None);

    let gate_up = (5376, 28_672);
    assert_eq!(
        gate_up_products(&a100, 1, [1509, 1501], gate_up, 4),
        [MFastLdsm { stages: 4 }; 2]
    );
    assert_eq!(
        gate_up_products(&a100, 1, [3057, 5400], gate_up, 4),
        [MFastLdsm { stages: 4 }; 2]
    );
    assert_eq!(
        gate_up_products(&a100, 1, [5678, 39_740], gate_up, 4),
        [NFastSwizzled { stages: 4 }; 2]
    );
    assert_eq!(
        gate_up_products(&a100, 1, [37_717, 128], gate_up, 4),
        [NFastSwizzled { stages: 4 }; 2]
    );
    assert_eq!(
        gate_up_products(&a100, 1, [128, 129], gate_up, 4),
        [NFastSwizzled { stages: 4 }; 2]
    );
    assert_eq!(
        gate_up_products(&a100, 1, [128, 513], gate_up, 4),
        [NFastSwizzled { stages: 4 }, MFastLdsm { stages: 4 }]
    );
    assert_eq!(
        gate_up_products(&a4000, 1, [1509, 1501], gate_up, 4),
        [NFastSwizzled { stages: 4 }; 2]
    );
    assert_eq!(
        gate_up_products(&a4000, 1, [256, 37_717], gate_up, 4),
        [NFastSwizzled { stages: 4 }; 2]
    );
    assert_eq!(
        gate_up_products(&a4000_large_l2, 1, [128, 129], gate_up, 4),
        [NFastSwizzled { stages: 4 }, MFastLdsm { stages: 4 }]
    );
    assert_eq!(
        gate_up_products(&a4000_large_l2, 1, [1509, 37_717], gate_up, 4),
        [
            MFastLdsm { stages: 4 },
            MFastStriped {
                tiles: 17,
                stripes: 18,
                one_barrier: false,
                stages: 4,
            }
        ]
    );
    assert_eq!(
        gate_up_products(&l4, 1, [1509, 37_717], gate_up, 4),
        [
            MFastLdsm { stages: 4 },
            MFastStriped {
                tiles: 23,
                stripes: 13,
                one_barrier: false,
                stages: 4,
            }
        ]
    );
    assert_eq!(
        gate_up_products(&h100, 1, [1509, 37_717], gate_up, 4),
        [MFastLdsm { stages: 4 }, NFastSwizzled { stages: 4 }]
    );
    assert_eq!(
        gate_up_products(&rtx4090, 1, [9935, 39_740], gate_up, 4),
        [
            MFastLdsm { stages: 4 },
            MFastStriped {
                tiles: 32,
                stripes: 10,
                one_barrier: false,
                stages: 4,
            }
        ]
    );
    assert_eq!(
        gate_up_products(&rtx4090, 1, [37_717, 0], gate_up, 4),
        [
            MFastStriped {
                tiles: 30,
                stripes: 10,
                one_barrier: false,
                stages: 4,
            },
            NFast
        ]
    );
    assert_eq!(
        gate_up_products(&optin_72k, 1, [37_717, 0], gate_up, 3),
        [
            MFastStriped {
                tiles: 30,
                stripes: 10,
                one_barrier: false,
                stages: 3,
            },
            NFast
        ]
    );
    assert_eq!(
        gate_up_products(&low_smem, 1, [1509, 1501], gate_up, 2),
        [MFastLdsm { stages: 2 }; 2]
    );
    assert_eq!(
        gate_up_products(&rtx4090_low_smem, 1, [9935, 37_717], gate_up, 2),
        [NFast; 2]
    );
    assert_eq!(
        gate_up_products(&g4, 1, [9935, 37_717], gate_up, 4),
        [
            MFastLdsm { stages: 4 },
            MFastStriped {
                tiles: 59,
                stripes: 5,
                one_barrier: true,
                stages: 2,
            }
        ]
    );
    assert_eq!(
        gate_up_products(&g4, 1, [39_740, 37_717], gate_up, 4),
        [
            MFastStriped {
                tiles: 63,
                stripes: 5,
                one_barrier: false,
                stages: 4,
            },
            MFastStriped {
                tiles: 59,
                stripes: 5,
                one_barrier: true,
                stages: 2,
            }
        ]
    );
    assert_eq!(
        gate_up_products(&g4_sm121, 1, [9935, 37_717], gate_up, 4),
        gate_up_products(&g4, 1, [9935, 37_717], gate_up, 4)
    );
    assert_eq!(
        gate_up_products(&g4_sm121, 1, [39_740, 37_717], gate_up, 4),
        gate_up_products(&g4, 1, [39_740, 37_717], gate_up, 4)
    );
    assert_eq!(
        gate_up_products(&gb10, 1, [30_720, 0], (1024, 28_672), 4),
        [
            MFastStriped {
                tiles: 60,
                stripes: 4,
                one_barrier: true,
                stages: 2,
            },
            NFast,
        ]
    );
    assert_eq!(
        gate_up_products(&t4, 1, [1509, 37_717], gate_up, 2),
        [NFastSwizzled { stages: 2 }; 2]
    );
    assert_eq!(
        gate_up_products(&t4_low_smem, 1, [1509, 37_717], gate_up, 2),
        [NFast; 2]
    );
    assert_eq!(
        gate_up_products(&v100, 1, [1509, 37_717], gate_up, 2),
        [NFast; 2]
    );
    assert_eq!(
        gate_up_products(&gfx1100, 2, [1509, 1501], gate_up, 2),
        [NFast; 2]
    );
    assert_eq!(
        gate_up_products(&gfx1100, 2, [9935, 37_717], gate_up, 2),
        [NFast; 2]
    );
    assert_eq!(
        gate_up_products(&gfx1100_large_l2, 2, [1509, 37_717], gate_up, 2),
        [
            MFastLdsm { stages: 2 },
            MFastStriped {
                tiles: 19,
                stripes: 16,
                one_barrier: false,
                stages: 2,
            }
        ]
    );
    assert_eq!(
        gate_up_products(&gfx1030, 2, [1509, 37_717], gate_up, 2),
        [NFast; 2]
    );
    // Stage step-down on 72 KiB / 48 KiB opt-in SMEM, below-TC tail stays NFast, and L2-fit shape uses NFastSwizzled.
    let small_l2_72k = mock_device_info(86, 48, 4 << 20, 73_728);
    assert_eq!(
        gate_up_products(&small_l2_72k, 1, [37_717, 16], gate_up, 3),
        [NFastSwizzled { stages: 3 }, NFast]
    );
    assert_eq!(
        gate_up_products(&low_smem, 1, [37_717, 16], gate_up, 2),
        [NFastSwizzled { stages: 2 }, NFast]
    );
    assert_eq!(
        gate_up_products(&a100, 1, [37_717, 0], (5376, 7168), 4),
        [NFastSwizzled { stages: 4 }, NFast]
    );
}

#[test]
fn convrot_cached_products_and_ragged_stripes_accept_noncanonical_shapes() {
    let gfx = mock_hip_device_info("gfx1100", 48, 6 << 20, 65_536);
    for sm in [120u32, 121] {
        let sm12x = mock_device_info(sm, 188, 128 << 20, 101_376);
        let [stripe, tail] = gate_up_products(&sm12x, 1, [37_845, 0], (5376, 28_672), 2);
        assert_eq!(
            (qkv_product_eligible(&gfx, 1025, (2048, 2047)), stripe, tail),
            (
                true,
                ProductKernel::MFastStriped {
                    tiles: 60,
                    stripes: 5,
                    one_barrier: true,
                    stages: 2
                },
                ProductKernel::NFast
            )
        );
    }
}

#[test]
fn convrot_product_bounds_cover_cache_wave_dot_and_grid_edges() -> Result<()> {
    let (rows, k, n) = (1025, 2048, 2047);
    let mut gfx = mock_hip_device_info("gfx1100", 72, k * n, 49_152);
    assert!(qkv_product_eligible(&gfx, rows, (k, n)));
    assert!(!qkv_product_eligible(&gfx, rows - 1, (k, n)));
    assert!(!qkv_product_eligible(&gfx, rows, (k, 1920)));
    gfx.l2_bytes -= 1;
    assert!(!qkv_product_eligible(&gfx, rows, (k, n)));
    gfx.l2_bytes += 1;
    gfx.max_threads = 511;
    assert!(!qkv_product_eligible(&gfx, rows, (k, n)));
    let mut g4 = mock_device_info(120, 188, 128 << 20, 101_376);
    for (m, width, cols, fits) in [
        (16, 64, 1, false),
        (17, 64, 1, true),
        (17, 0, 1, false),
        (17, 65, 1, false),
        (17, 64, 0, false),
        (17, 131_008, 1, true),
        (17, 131_072, 1, false),
        (usize::MAX, 64, 1, false),
        (17, 64, usize::MAX, false),
    ] {
        assert_eq!(qkv_product_eligible(&g4, m, (width, cols)), fits);
    }
    let cached = ProductKernel::NFastLdsm;
    cached.check_grid(&gfx.arch, rows, n, [8, 9, 1])?;
    assert!(cached.check_grid(&gfx.arch, rows, n, [8, 8, 1]).is_err());
    let [stripe, _] = gate_up_products(&g4, 1, [37_845, 0], (5376, 28_672), 2);
    stripe.check_grid(&g4.arch, 37_845, 28_672, [60, 112, 5])?;
    for limits in [[59, 112, 5], [60, 111, 5], [60, 112, 4]] {
        assert!(stripe.check_grid(&g4.arch, 37_845, 28_672, limits).is_err());
    }
    assert!(matches!(
        gate_up_products(&g4, 1, [37_845, 0], (5376, 28_672), 3)[0],
        ProductKernel::MFastStriped {
            one_barrier: false,
            stages: 3,
            ..
        }
    ));
    for (two, one, expected) in [(1, Some(1), true), (2, Some(1), false), (1, None, false)] {
        let mut qualified = stripe;
        qualified.qualify_one_barrier(two, one);
        assert_eq!(
            qualified,
            ProductKernel::MFastStriped {
                tiles: 60,
                stripes: 5,
                one_barrier: expected,
                stages: 2
            }
        );
    }
    g4.max_threads = 511;
    assert!(!matches!(
        gate_up_products(&g4, 1, [37_845, 0], (5376, 28_672), 2)[0],
        ProductKernel::MFastStriped {
            one_barrier: true,
            ..
        }
    ));
    Ok(())
}

fn row(r: usize, i: usize) -> f32 {
    ((((r * 17 + i * 3) % 23) as f64) * 0.05 - 0.4) as f32
}

fn code(n: usize, i: usize) -> i8 {
    (((n * 13 + i * 5) % 255) as i16 - 127) as i8
}

fn activation(rows: usize, k: usize) -> Vec<f32> {
    (0..rows)
        .flat_map(|r| (0..k).map(move |i| row(r, i)))
        .collect()
}

fn weight(n: usize, k: usize) -> Vec<i8> {
    (0..n)
        .flat_map(|col| (0..k).map(move |i| code(col, i)))
        .collect()
}

fn bits(y: &[bf16]) -> Vec<i16> {
    y.iter().map(|v| v.to_bits() as i16).collect()
}

/// Definition forward below 17 rows, group 256, N = 2.
/// bf16 bits, wscale 0.0125 and 0.03125.
const M1: [i16; 2] = [16484, 16398];
const M16: [i16; 32] = [
    16484, 16398, -16336, -16045, -16089, -15970, -16076, -16099, -16997, -16278, 16435, 16585,
    -16278, -16477, -16356, 16681, 16678, 16796, 16521, 16572, -16230, -16464, -16395, 16690,
    16435, -16199, -16213, -15994, -16089, -16161, -16219, -16128,
];

#[test]
fn hadamard_group_256_matches_the_regular_corners() {
    assert_eq!(hadamard(256, 0, 0), 0.0625);
    assert_eq!(hadamard(256, 0, 3), -0.0625);
    assert_eq!(hadamard(256, 3, 0), -0.0625);
    let mut sum = 0.0f32;
    for col in 0..256 {
        sum += hadamard(256, 0, col);
    }
    assert_eq!(sum, 1.0);
}

#[test]
fn convrot_matches_the_definition_below_the_tensor_core_rows() -> Result<()> {
    let k = 256;
    let n = 2;
    let group = 256;
    let qweight = weight(n, k);
    let wscale = [0.0125f64 as f32, 0.03125f64 as f32];
    for (rows, expected) in [(1, &M1[..]), (16, &M16[..])] {
        let y = linear(&activation(rows, k), k, group, &qweight, n, &wscale)?;
        let got = bits(&y);
        let mut differ = 0usize;
        for (a, b) in got.iter().zip(expected) {
            if a != b {
                differ += 1;
            }
        }
        ensure!(
            differ == 0 && got.len() == expected.len(),
            "convrot M={rows} differing bits {differ}"
        );
    }
    let y = linear(&activation(1, k), k, group, &qweight, n, &wscale)?;
    let mut shifted = wscale;
    shifted[0] *= 2.0;
    let scale_off = linear(&activation(1, k), k, group, &qweight, n, &shifted)?;
    ensure!(
        bits(&scale_off) != bits(&y),
        "a doubled wscale reproduced the definition bits"
    );
    let omitted = linear_omitting_rotation(&activation(1, k), k, &qweight, n, &wscale)?;
    ensure!(
        bits(&omitted) != M1.to_vec() && bits(&omitted) != bits(&y),
        "omitting the rotation reproduced the definition bits"
    );
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
mod device {
    use super::super::plan::{
        fwht_max_dynamic_smem, gate_up_products, m_fast_stage, n_fast_swizzle_stage,
        qkv_product_eligible,
    };
    use super::super::runtime::product_residency;
    use super::super::{H4, TENSOR_CORE_ROWS, int8_product, power_of_four, write_product_row};
    use super::linear_omitting_rotation;
    use crate::backend::cuda::Device;
    use crate::backend::gpu::DevicePtr;
    use crate::convrot::{
        ConvrotArgs, ConvrotFns, ProductKernel, RotatePlan, derive_rotate_plan,
        gate_up_product_order, launch_device, launch_product, launch_rotate_quant, load_convrot,
        n_fast_product,
    };
    use crate::test_support::bit_diff;
    use anyhow::{Context, Result, ensure};
    use half::bf16;

    include!("convrot_device_support.rs");
    include!("convrot_kernel_tests.rs");
    include!("convrot_product_tests.rs");
    include!("convrot_sass_tests.rs");
}
