use super::*;

#[test]
fn prefill_core_respects_model_precision_and_device_resources() {
    use crate::model_spec::Architecture;
    let mut info = DeviceInfo {
        name: String::new(),
        arch: crate::backend::setup::DeviceArchitecture::Cuda(86),
        sms: 48,
        l2_bytes: 0,
        warp: 32,
        max_threads: 1024,
        shared_bytes: 48 * 1024,
        sm_shared_bytes: 100 * 1024,
        cooperative: false,
        optin_shared_bytes: 99 * 1024,
        clock_khz: 1_560_000,
        memory_bytes_per_second: 448_064_000_000.0,
    };
    // (architecture, SMs, chunkwise): sm75 runs each m16n8k16 as two mma.m16n8k8.f16; sm70 has neither.
    for (arch, sms, chunkwise) in [(75, 40, true), (70, 40, false), (89, 128, true)] {
        info.arch = crate::backend::setup::DeviceArchitecture::Cuda(arch);
        info.sms = sms;
        let policy = GdnPolicy::for_model(&info, Architecture::Qwen35Text);
        assert_eq!(policy.cw_p2, chunkwise, "sm{arch}");
        assert_eq!(policy, GdnPolicy::for_model(&info, Architecture::Glm5Next));
        let fp32 = GdnPolicy::for_model(&info, Architecture::MiniCpmV47);
        assert_eq!(fp32.identity(), GdnSpec::PLAN_ID);
        for rows in [1, 4, 5, 32, 223, 294, 482, 1024, 4096] {
            assert!(!fp32.cw_p2_for_step(rows), "sm{arch} rows={rows}");
        }
        assert!(!policy.cw_p2_for_step(MIN_VERIFY_ROWS));
        for rows in [MIN_VERIFY_ROWS + 1, 4096] {
            assert_eq!(policy.cw_p2_for_step(rows), chunkwise, "sm{arch}");
        }
    }
    // T4: 64 KiB opt-in shared memory.
    let optin = info.optin_shared_bytes;
    info.optin_shared_bytes = 64 << 10;
    info.arch = crate::backend::setup::DeviceArchitecture::Cuda(75);
    info.sms = 40;
    assert!(GdnPolicy::for_device(&info).cw_p2_for_step(4096));
    info.optin_shared_bytes = optin;
    info.arch = crate::backend::setup::DeviceArchitecture::Cuda(90);
    info.sms = 128;
    for (threads, shared, eligible) in [
        (256, cw_p2::SMEM_BYTES, true),
        (255, cw_p2::SMEM_BYTES, false),
        (256, cw_p2::SMEM_BYTES - 1, false),
    ] {
        info.max_threads = threads;
        info.optin_shared_bytes = shared as usize;
        assert_eq!(GdnPolicy::for_device(&info).cw_p2_for_step(4096), eligible);
    }
}
#[test]
fn exact_shared_arena_and_monotone_admission() -> Result<()> {
    let spec = GdnSpec::q38();
    let policy = GdnPolicy::P2;
    let direct_ws = GdnWorkspace::new(&spec, 2048, false)?;
    assert!(policy.workspace(&spec, 2048)?.bytes < direct_ws.bytes);
    for hv in [32, 48] {
        let spec = GdnSpec { hv, ..spec };
        let mut last = 0;
        for rows in 1..=65_535 {
            let p2 = policy.cw_p2_for_step(rows);
            let ws = GdnWorkspace::new(&spec, rows, p2)?;
            let bytes = policy.workspace(&spec, rows)?.bytes;
            assert!(bytes >= last, "non-monotone at hv={hv} rows={rows}");
            last = bytes;
            let base = ws.k_bf16.offset + ws.k_bf16.bytes;
            let original = base + if p2 { cw_p2_bytes(&spec, rows) } else { 0 };
            assert!(bytes <= original, "grew at hv={hv} rows={rows}");
            assert!(ws.p2.offset.is_multiple_of(256));
            assert!(ws.p2.offset + ws.p2.bytes <= bytes);
            if !p2 {
                assert_eq!(ws.p2.bytes, 0);
                assert_eq!(ws.p2_group_rows, 0);
                continue;
            }
            assert!(ws.p2_group_rows.is_multiple_of(CW_P2_CHUNK));
            assert!(ws.p2_group_rows > 0);
            assert_eq!(ws.p2.bytes, cw_p2_bytes(&spec, ws.p2_group_rows));
            for live in [
                ws.conv_out,
                ws.beta,
                ws.beta_fp32,
                ws.g,
                ws.q_fp32,
                ws.k_fp32,
                ws.q_bf16,
                ws.k_bf16,
            ] {
                assert!(
                    live.offset + live.bytes <= ws.p2.offset
                        || ws.p2.offset + ws.p2.bytes <= live.offset
                );
            }
            if rows >= 116 {
                assert_eq!(ws.p2.offset, ws.v_fp32.offset);
                assert!(ws.p2.bytes <= ws.v_fp32.bytes);
            }
            if rows == 4096 {
                assert_eq!(bytes, base);
                assert_eq!(ws.p2_group_rows, 2240);
            }
        }
    }
    assert!(policy.workspace(&spec, 0).is_err());
    let huge = GdnSpec {
        hv: u32::MAX,
        ..spec
    };
    assert!(cw_p2_bytes_checked(&huge, u32::MAX).is_err());
    assert_eq!(
        [cw_p1::S4_BYTES, cw_p1::S8_BYTES, cw_p1::S16_BYTES],
        [44800, 40704, 38656]
    );
    Ok(())
}

#[test]
fn value_head_geometry_bounds_every_workspace_region() -> Result<()> {
    for hv in [32, 48] {
        let spec = GdnSpec {
            hv,
            ..GdnSpec::q38()
        };
        let cd = (2 * spec.hk + hv) * 128;
        for rows in [MIN_VERIFY_ROWS, MIN_VERIFY_ROWS + 1, 37, 4096] {
            let ws = GdnWorkspace::new(&spec, rows, false)?;
            let padded = |n: u64| (n + 255) & !255;
            let rows = u64::from(rows);
            assert_eq!(ws.conv_out.bytes, padded(rows * u64::from(cd) * 2));
            assert_eq!(ws.beta.bytes, padded(rows * u64::from(hv) * 2));
            assert_eq!(ws.g.bytes, padded(rows * u64::from(hv) * 4));
            for region in [ws.q_fp32, ws.k_fp32, ws.v_fp32] {
                assert_eq!(region.bytes, padded(rows * u64::from(hv) * 128 * 4));
                assert!(region.offset + region.bytes <= ws.bytes);
            }
            assert_eq!(ws.v_fp32.offset + ws.v_fp32.bytes, ws.bytes);
            let compact = GdnWorkspace::new(&spec, rows as u32, true)?;
            let active = hv == 48 && rows > u64::from(MIN_VERIFY_ROWS);
            assert_eq!(compact.qk_heads, if active { spec.hk } else { hv });
            let width = rows * u64::from(compact.qk_heads) * 128;
            assert_eq!(compact.q_fp32.bytes, padded(width * 4));
            assert_eq!(compact.k_fp32.bytes, padded(width * 4));
            assert_eq!(
                compact.q_bf16.bytes,
                if active { padded(width * 2) } else { 0 }
            );
            assert_eq!(compact.k_bf16.bytes, compact.q_bf16.bytes);
            let mut end = 0;
            for region in [
                compact.conv_out,
                compact.beta,
                compact.beta_fp32,
                compact.g,
                compact.q_fp32,
                compact.k_fp32,
                compact.v_fp32,
                compact.q_bf16,
                compact.k_bf16,
            ] {
                assert!(region.offset >= end && region.offset.is_multiple_of(256));
                end = region.offset + region.bytes;
            }
            assert!(end <= compact.bytes);
        }
    }
    Ok(())
}

#[test]
fn per_channel_workspace_covers_gate_and_reused_slots() -> Result<()> {
    let spec = GdnSpec {
        hk: 64,
        hv: 64,
        rms_eps: 1e-5,
        gate_mode: crate::plan::op_contract::GdnGateMode::PerChannel {
            lower_bound: Some(-5.0),
        },
        ..GdnSpec::q38()
    };
    assert_eq!(spec.ab_width()?, 64 * 129);
    let slot_group = cw_p2_bytes(&spec, CW_P2_CHUNK);
    assert_eq!(slot_group, 5_275_648);
    for rows in [1, 65, 512, 4096] {
        let p2 = GdnPolicy::P2.cw_p2_for_step(rows);
        let ws = GdnWorkspace::new(&spec, rows, p2)?;
        assert_eq!(ws.g.bytes, (u64::from(rows) * 64 * 128 * 4 + 255) & !255);
        assert_eq!(ws.qk_heads, 64);
        assert_eq!(ws.q_bf16.bytes, 0);
        assert!(ws.p2.offset.is_multiple_of(256));
        assert!(ws.p2.offset + ws.p2.bytes <= ws.bytes);
        if p2 {
            let groups = match rows {
                512 => 3,
                4096 => 25,
                _ => 1,
            };
            assert_eq!(ws.p2_group_rows, groups * CW_P2_CHUNK);
            assert_eq!(ws.p2.bytes, u64::from(groups) * slot_group);
            if groups == 1 {
                assert!(ws.v_fp32.offset + ws.v_fp32.bytes <= ws.p2.offset);
            } else {
                assert_eq!(ws.p2.offset, ws.v_fp32.offset);
                assert!(ws.p2.bytes <= ws.v_fp32.bytes);
            }
        } else {
            assert_eq!(ws.p2.bytes, 0);
        }
    }
    Ok(())
}

#[test]
fn hip_f32_two_stage_policy_and_aliased_workspace() -> Result<()> {
    use crate::backend::setup::DeviceArchitecture;
    use crate::model_spec::Architecture;
    let mut info = DeviceInfo {
        name: "Radeon 8060S".into(),
        arch: DeviceArchitecture::Hip("gfx1151".into()),
        sms: 40,
        l2_bytes: 0,
        warp: 32,
        max_threads: 1024,
        shared_bytes: 64 * 1024,
        sm_shared_bytes: 64 * 1024,
        cooperative: false,
        optin_shared_bytes: 64 * 1024,
        clock_khz: 2_900_000,
        memory_bytes_per_second: 256_000_000_000.0,
    };
    let mut minicpm = GdnSpec::q38();
    minicpm.hv = 32;
    let qwen = GdnSpec::q38();
    let per_channel = GdnSpec {
        hk: 64,
        hv: 64,
        gate_mode: crate::plan::op_contract::GdnGateMode::PerChannel {
            lower_bound: Some(-5.0),
        },
        ..GdnSpec::q38()
    };

    for gfx in ["gfx1151", "gfx1100"] {
        info.arch = DeviceArchitecture::Hip(gfx.into());
        let policy = GdnPolicy::for_model(&info, Architecture::MiniCpmV47);
        assert_eq!(policy, GdnPolicy::for_device(&info));
        assert_eq!(policy.identity(), "gdn-plan-v5-c32-f32-2stage-w32");
        assert!(!policy.cw_p2_for_step(2048));
        assert!(!policy.cw_f32_for_step(&minicpm, MIN_VERIFY_ROWS));
        assert!(policy.cw_f32_for_step(&minicpm, MIN_VERIFY_ROWS + 1));
        assert!(policy.cw_f32_for_step(&qwen, 2048));
        assert!(!policy.cw_f32_for_step(&per_channel, 2048));
    }

    for (arch, optin, expected) in [
        (DeviceArchitecture::Hip("gfx1030".into()), 64 * 1024, false),
        (DeviceArchitecture::Hip("gfx1201".into()), 64 * 1024, false),
        (
            DeviceArchitecture::Hip("gfx1151".into()),
            CW_F32_H_SMEM as usize - 1,
            false,
        ),
        (
            DeviceArchitecture::Hip("gfx1151".into()),
            CW_F32_H_SMEM as usize,
            true,
        ),
    ] {
        info.arch = arch;
        info.optin_shared_bytes = optin;
        let policy = GdnPolicy::for_model(&info, Architecture::MiniCpmV47);
        assert_eq!(policy.cw_f32_for_step(&minicpm, 2048), expected);
    }

    info.arch = DeviceArchitecture::Hip("gfx1151".into());
    info.optin_shared_bytes = 64 * 1024;
    let policy = GdnPolicy::for_model(&info, Architecture::MiniCpmV47);
    let slot_group = cw_f32_bytes(&minicpm, CW_F32_CHUNK);
    assert_eq!(slot_group, 32 * 37_376);
    let mut prev_bytes = 0u64;
    for rows in [1, 4, 5, 32, 37, 72, 73, 200, 257, 2048] {
        let ws = GdnWorkspace::for_policy(&minicpm, rows, policy)?;
        assert_eq!(policy.workspace(&minicpm, rows)?.bytes, ws.bytes);
        assert!(
            ws.bytes >= prev_bytes,
            "monotone workspace failed at rows={rows}"
        );
        prev_bytes = ws.bytes;
        if rows <= MIN_VERIFY_ROWS {
            assert_eq!(ws.p2.bytes, 0);
            assert_eq!(ws.p2_group_rows, 0);
        } else if rows < 73 {
            assert!(ws.p2.offset >= ws.v_fp32.offset + ws.v_fp32.bytes);
            assert_eq!(ws.p2_group_rows, CW_F32_CHUNK);
            assert_eq!(ws.p2.bytes, slot_group);
        } else {
            assert_eq!(ws.p2.offset, ws.v_fp32.offset);
            assert!(ws.p2.bytes <= ws.v_fp32.bytes);
            if rows == 200 {
                assert_eq!(ws.p2_group_rows, 64);
            } else if rows == 2048 {
                assert_eq!(ws.p2_group_rows, 896);
                assert_eq!(ws.bytes, GdnWorkspace::new(&minicpm, 2048, false)?.bytes);
            }
        }
    }
    Ok(())
}
