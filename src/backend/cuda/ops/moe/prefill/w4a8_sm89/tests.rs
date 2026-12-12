use super::*;
use crate::backend::cuda::testing::W4A8Bounds;
use crate::backend::cuda::testing::W4A8PrefillSpec;
use crate::backend::cuda::testing::run_w4a8_prefill_suite;
use crate::test_support::sass::{cuobjdump_bin, function_sass, sm90_function_resources};

const HIDDEN: usize = 5120;
const INTERMEDIATE: usize = 2304;
const OUTPUT_ULP_TOL: u32 = 1;
const OUTPUT_ABS_TOL: f64 = 0.05;
const PROD_REL_RMS_TOL: f64 = 0.01;
const PROD_MAX_ABS_TOL: f64 = 96.0;

#[test]
fn moe_prefill_w4a8_sm89_e2m1_bridge_and_schedule_contract() -> Result<()> {
    use crate::backend::cuda::ops::moe::prefill::w4a8_sm90::moe_prefill_w4a8_sm90_eligible;
    use crate::backend::cuda::ops::moe::prefill::w4a8_sm90::moe_prefill_w4a8_sm90_max_m_tiles;
    use crate::backend::cuda::ops::moe::prefill::w4a8_sm90::moe_prefill_w4a8_sm90_scratch_bytes;
    use crate::backend::cuda::ops::moe::prefill::w4a8_sm90::validate_ue8m0_scales_sm90;
    use crate::backend::cuda::ops::moe::prefill::w4a8_sm120::moe_prefill_w4a8_max_m_tiles;
    use crate::backend::cuda::ops::moe::prefill::w4a8_sm120::moe_prefill_w4a8_sm120_eligible;
    use crate::backend::cuda::ops::moe::prefill::w4a8_sm120::moe_prefill_w4a8_sm120_scratch_bytes;
    use crate::backend::cuda::ops::moe::prefill::w4a8_sm120::validate_ue8m0_scales;
    assert!(moe_prefill_w4a8_sm89_eligible(89) && !moe_prefill_w4a8_sm89_eligible(90));
    assert!(
        moe_prefill_w4a8_sm120_eligible(120)
            && moe_prefill_w4a8_sm120_eligible(121)
            && !moe_prefill_w4a8_sm120_eligible(89)
    );
    assert!(moe_prefill_w4a8_sm90_eligible(90) && !moe_prefill_w4a8_sm90_eligible(89));

    for check_scale in [
        validate_ue8m0_scales_sm89,
        validate_ue8m0_scales,
        validate_ue8m0_scales_sm90,
    ] {
        check_scale("expert0.gate_scales", &[0x00, 0x7f, 0xfe])?;
        assert!(check_scale("expert0.down_scales", &[0x7f, 0xff]).is_err());
    }

    assert_eq!(moe_prefill_w4a8_sm89_max_m_tiles(2048, 6, 384, 32)?, 768);
    assert_eq!(moe_prefill_w4a8_sm89_max_m_tiles(4096, 6, 384, 64)?, 768);
    assert_eq!(moe_prefill_w4a8_max_m_tiles(512, 6, 384, 32)?, 480);
    assert_eq!(moe_prefill_w4a8_max_m_tiles(17, 6, 384, 32)?, 102);
    assert_eq!(moe_prefill_w4a8_sm90_max_m_tiles(512, 6, 384)?, 432);
    assert_eq!(moe_prefill_w4a8_sm90_max_m_tiles(17, 6, 384)?, 102);

    for bytes in [
        moe_prefill_w4a8_sm89_scratch_bytes(2048, 6, 384, 5120, 2304)?,
        moe_prefill_w4a8_sm120_scratch_bytes(2048, 6, 384, 5120, 2304)?,
        moe_prefill_w4a8_sm90_scratch_bytes(2048, 6, 384, 5120, 2304)?,
    ] {
        assert!(bytes > 100_000_000 && bytes < 115_000_000);
    }
    assert!(moe_prefill_w4a8_sm120_scratch_bytes(16, 6, 384, 5120, 32).is_err());
    assert!(moe_prefill_w4a8_sm90_scratch_bytes(16, 6, 384, 5120, 32).is_err());
    Ok(())
}

#[test]
fn moe_prefill_w4a8_sm89_cubin_is_qmma_and_spill_free() -> Result<()> {
    if !cubin::arches().contains(&89) {
        return Ok(());
    }
    let bytes = cubin::bytes("moe_prefill_w4a8_sm89", 89)
        .context("moe_prefill_w4a8_sm89 sm_89 cubin missing")?;
    ensure!(&bytes[..4] == b"\x7fELF", "sm_89 cubin is not ELF");
    let path = std::env::temp_dir().join(format!(
        "moe-prefill-w4a8-sm89-gate-{}.cubin",
        std::process::id()
    ));
    std::fs::write(&path, bytes).context("write sm_89 cubin")?;
    let sass_out = std::process::Command::new(cuobjdump_bin())
        .args(["-sass"])
        .arg(&path)
        .output()
        .context("cuobjdump -sass")?;
    let res_out = std::process::Command::new(cuobjdump_bin())
        .args(["-res-usage"])
        .arg(&path)
        .output()
        .context("cuobjdump -res-usage")?;
    let _ = std::fs::remove_file(&path);
    ensure!(sass_out.status.success() && res_out.status.success());
    let sass_text = String::from_utf8_lossy(&sass_out.stdout);
    let res_text = String::from_utf8_lossy(&res_out.stdout);
    for (symbol, want_qmma, min_ldsm, max_reg) in [
        (MOE_W4A8_SM89_ACT_QUANT, 0usize, 0usize, 64u32),
        (MOE_W4A8_SM89_COUNT_SCAN, 0, 0, 64),
        (MOE_W4A8_SM89_PERMUTE, 0, 0, 80),
        (MOE_W4A8_SM89_GATE_UP_M32, 16, 10, 128),
        (MOE_W4A8_SM89_GATE_UP_M64, 16, 10, 128),
        (MOE_W4A8_SM89_DOWN_M32, 8, 6, 128),
        (MOE_W4A8_SM89_DOWN_M64, 16, 8, 128),
    ] {
        let body = function_sass(&sass_text, symbol)
            .with_context(|| format!("{symbol} missing from sm_89 SASS"))?;
        let ops: Vec<&str> = body
            .split_whitespace()
            .map(|w| w.trim_end_matches(';'))
            .filter(|w| w.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
            .collect();
        let qmma = ops
            .iter()
            .filter(|o| o.starts_with("QMMA.16832.F32.E4M3.E4M3"))
            .count();
        let ldsm = ops.iter().filter(|o| o.starts_with("LDSM.")).count();
        let spills = ops
            .iter()
            .filter(|&&o| {
                o == "STL" || o.starts_with("STL.") || o == "LDL" || o.starts_with("LDL.")
            })
            .count();
        let (reg, stack, local) = sm90_function_resources(&res_text, symbol)?;
        ensure!(
            qmma == want_qmma
                && ldsm >= min_ldsm
                && reg <= max_reg
                && stack == 0
                && local == 0
                && spills == 0,
            "sm_89 {symbol} failed SASS/resource gate: QMMA={qmma}/{want_qmma} LDSM={ldsm} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "GPU lease; Ada sm_89 DeepSeek-V4.1 W4A8 grouped MoE prefill F64 oracle"]
fn moe_prefill_w4a8_mma_matches_oracle_and_controls_gpu() -> Result<()> {
    let ctx = crate::backend::cuda::cubin::test_context(0)?;
    let sm = cubin::capability(&ctx)?;
    ensure!(
        moe_prefill_w4a8_sm89_eligible(sm),
        "RUNNER_FAIL sm_89 W4A8 MoE prefill gate requires sm_89 (got sm_{sm})"
    );
    unsafe {
        ctx.disable_event_tracking();
    }
    let stream = ctx.new_stream()?;
    let ops = MoePrefillW4A8Mma::new(&ctx)?;
    let dispatch = |a: crate::backend::cuda::testing::W4A8PrefillArgs<'_>| {
        ops.run_with_tile(
            &stream,
            MoePrefillW4A8MmaDispatch {
                x: a.x,
                ids: a.ids,
                route_weights: a.route_weights,
                slots: a.slots,
                slot_valid: a.slot_valid,
                intermediate: a.intermediate,
                swiglu_limit: a.swiglu_limit,
                contributions: a.contributions,
            },
            &a.scratch,
            a.use_m64,
        )
    };
    run_w4a8_prefill_suite(
        &stream,
        &W4A8PrefillSpec {
            tag: "sm89.exact",
            hidden: 64,
            inter: 64,
            cases: &[(17, false), (65, true)],
            exact_scales: true,
            bounds: W4A8Bounds::Ulp {
                ulp: OUTPUT_ULP_TOL,
                abs: OUTPUT_ABS_TOL,
            },
        },
        moe_prefill_w4a8_sm89_scratch_bytes,
        dispatch,
    )?;
    run_w4a8_prefill_suite(
        &stream,
        &W4A8PrefillSpec {
            tag: "sm89",
            hidden: HIDDEN,
            inter: INTERMEDIATE,
            cases: &[(17, false), (129, true)],
            exact_scales: false,
            bounds: W4A8Bounds::RelRms {
                rel_rms: PROD_REL_RMS_TOL,
                max_abs: PROD_MAX_ABS_TOL,
            },
        },
        moe_prefill_w4a8_sm89_scratch_bytes,
        dispatch,
    )
}
