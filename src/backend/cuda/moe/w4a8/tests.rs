use super::*;
use crate::backend::cuda::Device;
use crate::backend::cuda::moe::testing;
use crate::test_support::w4a8::{ExpertHost, fake, fake_mut, pattern, w4a8_oracle_row};
use anyhow::Result;

const HIDDEN: usize = 5120;
const INTERMEDIATE: usize = 2304;
const LIMIT: f32 = 10.0;
const OUTPUT_ULP_TOL: u32 = 1;
const OUTPUT_ABS_TOL: f64 = 1e-1;

#[test]
fn routed_dispatch_checks_both_write_spans() -> Result<()> {
    let hidden = 5120;
    let intermediate = 2304;
    let len = u32::try_from(scratch_bytes(hidden, intermediate))?;
    let tmp = fake::<u8, 1>([len], 0x100000);
    let mut output = fake_mut::<bf16, 3>([1, 6, hidden], 0x200000);
    let mut call = W4A8Dispatch {
        x: fake([1, hidden], 0x300000),
        ids: fake([1, 6], 0x400000),
        route_weights: fake([1, 6], 0x400000),
        slots: fake([384, 6], 0x500000),
        slot_valid: fake([384], 0x600000),
        intermediate,
        swiglu_limit: LIMIT,
        contributions: &mut output,
        projection_capture: None,
    };
    validate_dispatch(&call, &tmp)?;
    call.route_weights.ptr = tmp.ptr + 16;
    assert!(validate_dispatch(&call, &tmp).is_err());
    call.route_weights.ptr = call.contributions.0.ptr + 16;
    assert!(validate_dispatch(&call, &tmp).is_err());
    call.route_weights.ptr = tmp.ptr + tmp.span_bytes;
    validate_dispatch(&call, &tmp)?;
    let mut short = tmp;
    short.shape[0] = 1;
    assert!(validate_dispatch(&call, &short).is_err());

    let (h, i) = (256u32, 128u32);
    let weights = W4A8ExpertWeights {
        gate_codes: fake([i, h / 2], 0x1000),
        gate_scales: fake([i, h / 32], 0x5000),
        up_codes: fake([i, h / 2], 0x6000),
        up_scales: fake([i, h / 32], 0xA000),
        down_codes: fake([h, i / 2], 0xB000),
        down_scales: fake([h, i / 32], 0xF000),
    };
    let out = fake_mut::<bf16, 1>([h], 0x11000);
    let scratch = fake_mut::<u8, 1>([scratch_bytes(h, i) as u32], 0x12000);
    let input = W4A8Inputs {
        x: fake([h], 0x10000),
        weights: &weights,
        route_weight: bf16::from_f32(0.5),
        swiglu_limit: LIMIT,
    };
    validate(input, &scratch.0, &out.0)?;
    let mut bad = input;
    bad.route_weight = bf16::from_f32(f32::NAN);
    assert!(validate(bad, &scratch.0, &out.0).is_err());
    assert!(validate(input, &fake_mut::<u8, 1>([16], 0x12000).0, &out.0).is_err());
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a GPU window"]
fn w4a8_rejects_nonfinite_activations() -> Result<()> {
    testing::check_expert_quant_nonfinite("w4a8_rejects_nonfinite_activations", |ctx| {
        Ok(MoeExpertW4A8::new(ctx)?.act_quant)
    })
}

#[test]
#[ignore = "requires coordinator-granted GPU window; FF_Q38_GPU_WINDOW=granted"]
fn w4a8_expert_matches_oracle() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let ops = MoeExpertW4A8::new(&device.ctx)?;
    let bytes = scratch_bytes(HIDDEN as u32, INTERMEDIATE as u32) as usize;
    let x_host: Vec<bf16> = (0..HIDDEN)
        .map(|i| bf16::from_f32((pattern(i, 0.11) * 0.2) as f32))
        .collect();
    let ex = ExpertHost::new(0, HIDDEN, INTERMEDIATE);
    let route_weight = bf16::from_f32(0.5);
    let expected = w4a8_oracle_row(&x_host, &ex, route_weight.to_f32(), LIMIT, true);
    let wrong_gate: Vec<u8> = ex.gate_codes.iter().map(|b| b.rotate_left(4)).collect();
    let xb = testing::upload_device(&device, x_host)?;
    let gb = testing::upload_device(&device, ex.gate_codes)?;
    let gs = testing::upload_device(&device, ex.gate_scales)?;
    let ub = testing::upload_device(&device, ex.up_codes)?;
    let us = testing::upload_device(&device, ex.up_scales)?;
    let db = testing::upload_device(&device, ex.down_codes)?;
    let ds = testing::upload_device(&device, ex.down_scales)?;
    let wb = testing::upload_device(&device, wrong_gate)?;
    device.finish_upload()?;
    let out = testing::zeros::<bf16>(s, HIDDEN)?;
    let wrong_out = testing::zeros::<bf16>(s, HIDDEN)?;
    let scratch = testing::zeros::<u8>(s, bytes)?;
    let (h, i) = (HIDDEN as u32, INTERMEDIATE as u32);
    let weights = W4A8ExpertWeights {
        gate_codes: testing::dense(&gb, s, i, h / 2)?,
        gate_scales: testing::dense(&gs, s, i, h / 32)?,
        up_codes: testing::dense(&ub, s, i, h / 2)?,
        up_scales: testing::dense(&us, s, i, h / 32)?,
        down_codes: testing::dense(&db, s, h, i / 2)?,
        down_scales: testing::dense(&ds, s, h, i / 32)?,
    };
    let input = W4A8Inputs {
        x: testing::view(&xb, s, [h], [1])?,
        weights: &weights,
        route_weight,
        swiglu_limit: LIMIT,
    };
    let mut out_view = testing::mut_view(&out, s, [h], [1])?;
    let mut wrong_view = testing::mut_view(&wrong_out, s, [h], [1])?;
    let scratch_view = testing::mut_view(&scratch, s, [bytes as u32], [1])?;
    ops.run(s, input, &scratch_view.0, &mut out_view)?;
    let wrong_weights = W4A8ExpertWeights {
        gate_codes: testing::dense(&wb, s, i, h / 2)?,
        ..weights
    };
    ops.run(
        s,
        W4A8Inputs {
            weights: &wrong_weights,
            ..input
        },
        &scratch_view.0,
        &mut wrong_view,
    )?;
    s.synchronize()?;
    testing::assert_ulp_and_control(
        "w4a8.expert0",
        &s.clone_dtoh(&out)?,
        &expected,
        &s.clone_dtoh(&wrong_out)?,
        OUTPUT_ULP_TOL,
        OUTPUT_ABS_TOL,
    )
}
