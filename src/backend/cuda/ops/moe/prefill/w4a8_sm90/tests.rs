use super::*;
use crate::backend::cuda::testing::W4A8Bounds;
use crate::backend::cuda::testing::W4A8PrefillSpec;
use crate::backend::cuda::testing::run_w4a8_prefill_suite;
use crate::test_support::sass::{cuobjdump_bin, function_sass, sm90_function_resources};

const HIDDEN: usize = 5120;
const INTERMEDIATE: usize = 2304;
const OUTPUT_ULP_TOL: u32 = 1;
const OUTPUT_ABS_TOL: f64 = 0.1;

#[test]
fn moe_prefill_w4a8_sm90_cubin_is_wgmma_and_spill_free() -> Result<()> {
    if cubin::arches().contains(&89) {
        ensure!(
            cubin::bytes("moe_prefill_w4a8_sm90", 89).is_none(),
            "moe_prefill_w4a8_sm90 unexpectedly present for sm_89"
        );
    }
    if !cubin::arches().contains(&90) {
        return Ok(());
    }
    let bytes = cubin::bytes("moe_prefill_w4a8_sm90", 90)
        .context("moe_prefill_w4a8_sm90 sm_90 cubin missing")?;
    ensure!(&bytes[..4] == b"\x7fELF", "sm_90 cubin is not ELF");
    let path = std::env::temp_dir().join(format!(
        "moe-prefill-w4a8-sm90-gate-{}.cubin",
        std::process::id()
    ));
    std::fs::write(&path, bytes).context("write sm_90 cubin")?;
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
    for (symbol, want_gmma, min_fence, min_prmt, max_reg) in [
        (MOE_W4A8_SM90_ACT_QUANT, 0usize, 0usize, 0usize, 64u32),
        (MOE_W4A8_SM90_COUNT_SCAN, 0, 0, 0, 64),
        (MOE_W4A8_SM90_PERMUTE, 0, 0, 0, 80),
        (MOE_W4A8_SM90_GATE_UP_M64, 4, 2, 32, 168),
        (MOE_W4A8_SM90_DOWN_M64, 2, 2, 16, 128),
    ] {
        let body = function_sass(&sass_text, symbol)
            .with_context(|| format!("{symbol} missing from sm_90a SASS"))?;
        let ops: Vec<&str> = body
            .split_whitespace()
            .map(|w| w.trim_end_matches(';'))
            .filter(|w| w.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
            .collect();
        let gmma = ops
            .iter()
            .filter(|o| o.starts_with("QGMMA.64x64x32.F32.E4M3.E4M3"))
            .count();
        let wga = ops.iter().filter(|&&o| o == "WARPGROUP.ARRIVE").count();
        let wgd = ops
            .iter()
            .filter(|o| o.starts_with("WARPGROUP.DEPBAR"))
            .count();
        let fence = ops
            .iter()
            .filter(|o| o.starts_with("FENCE.VIEW.ASYNC"))
            .count();
        let ldsm = ops.iter().filter(|o| o.starts_with("LDSM.")).count();
        let prmt = ops.iter().filter(|&&o| o == "PRMT").count();
        let spills = ops
            .iter()
            .filter(|&&o| {
                o == "STL" || o.starts_with("STL.") || o == "LDL" || o.starts_with("LDL.")
            })
            .count();
        let (reg, stack, local) = sm90_function_resources(&res_text, symbol)?;
        ensure!(
            gmma == want_gmma
                && wga == want_gmma
                && wgd == want_gmma
                && fence >= min_fence
                && ldsm == 0
                && prmt >= min_prmt
                && reg <= max_reg
                && stack == 0
                && local == 0
                && spills == 0,
            "sm_90a {symbol} failed SASS/resource gate: QGMMA={gmma}/{want_gmma} WGA={wga} WGD={wgd} FENCE={fence} LDSM={ldsm} PRMT={prmt} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "GPU lease; Hopper sm_90a DeepSeek-V4.1 W4A8 grouped MoE prefill F64 oracle"]
fn moe_prefill_w4a8_sm90_matches_oracle_and_controls_gpu() -> Result<()> {
    let ctx = crate::backend::cuda::cubin::test_context(0)?;
    let sm = cubin::capability(&ctx)?;
    ensure!(
        moe_prefill_w4a8_sm90_eligible(sm),
        "RUNNER_FAIL sm_90a W4A8 MoE prefill gate requires sm_90 (got sm_{sm})"
    );
    unsafe {
        ctx.disable_event_tracking();
    }
    let stream = ctx.new_stream()?;
    let ops = MoePrefillW4A8Sm90::new(&ctx)?;
    let dispatch = |a: crate::backend::cuda::testing::W4A8PrefillArgs<'_>| {
        ops.run(
            &stream,
            MoePrefillW4A8Sm90Dispatch {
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
        )
    };
    for &(hidden, inter, cases) in &[
        (192usize, 192usize, &[(17usize, true)][..]),
        (HIDDEN, INTERMEDIATE, &[(17, true), (129, true)][..]),
    ] {
        run_w4a8_prefill_suite(
            &stream,
            &W4A8PrefillSpec {
                tag: "sm90",
                hidden,
                inter,
                cases,
                exact_scales: false,
                bounds: W4A8Bounds::Ulp {
                    ulp: OUTPUT_ULP_TOL,
                    abs: OUTPUT_ABS_TOL,
                },
            },
            moe_prefill_w4a8_sm90_scratch_bytes,
            dispatch,
        )?;
    }
    Ok(())
}
