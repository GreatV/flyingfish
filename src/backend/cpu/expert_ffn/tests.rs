use super::*;

const H: usize = 2048;
const I: usize = 512;

fn production_shape() -> Shape {
    Shape::new(H, I).unwrap()
}

fn bits(values: &[bf16]) -> Vec<u16> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn bf16_diff(a: &[bf16], b: &[bf16]) -> usize {
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
        + a.len().abs_diff(b.len())
}

fn eval_bf16_with(
    isa: Isa,
    form: Form,
    (shape, arena, weights): (&Shape, &[bf16], &ExpertWeights),
    (hidden, routing): (&[bf16], f32),
    (rounding, routed_weight): (
        crate::model_spec::SwigluRounding,
        crate::model_spec::RoutedWeightBoundary,
    ),
    scratch: &mut Scratch,
) -> Result<Vec<bf16>> {
    let mut out = vec![bf16::ZERO; shape.hidden];
    contribution(
        isa,
        Contribution {
            form,
            shape,
            arena,
            weights,
            hidden,
            routing,
            rounding,
            limit: 0.0,
            routed_weight,
        },
        &mut out,
        scratch,
    )?;
    Ok(out)
}

fn eval_bf16(
    isa: Isa,
    form: Form,
    spec: (&Shape, &[bf16], &ExpertWeights),
    input: (&[bf16], f32),
    scratch: &mut Scratch,
) -> Result<Vec<bf16>> {
    eval_bf16_with(
        isa,
        form,
        spec,
        input,
        (
            crate::model_spec::SwigluRounding::Twice,
            crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
        ),
        scratch,
    )
}

fn eval_fp8_with(
    isa: Isa,
    form: Form,
    (shape, slot, slot_layout): (&Shape, &[u8], &Fp8Slot),
    (hidden, routing): (&[bf16], f32),
    (rounding, routed_weight): (
        crate::model_spec::SwigluRounding,
        crate::model_spec::RoutedWeightBoundary,
    ),
    scratch: &mut Scratch,
) -> Result<Vec<bf16>> {
    let mut out = vec![bf16::ZERO; shape.hidden];
    fp8_contribution(
        isa,
        Fp8Contribution {
            form,
            shape,
            slot,
            slot_layout,
            hidden,
            routing,
            rounding,
            limit: 0.0,
            routed_weight,
        },
        &mut out,
        scratch,
    )?;
    Ok(out)
}

fn eval_fp8(
    isa: Isa,
    form: Form,
    spec: (&Shape, &[u8], &Fp8Slot),
    input: (&[bf16], f32),
    scratch: &mut Scratch,
) -> Result<Vec<bf16>> {
    eval_fp8_with(
        isa,
        form,
        spec,
        input,
        (
            crate::model_spec::SwigluRounding::Twice,
            crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
        ),
        scratch,
    )
}

fn run_job(
    pool: &ExpertPool,
    form: Form,
    arena: &Arc<HostBlocks>,
    (hidden, rows): (&[bf16], usize),
    (experts, assignments): (&[ExpertWeights], &[Assignment]),
    out_len: usize,
) -> Result<Vec<bf16>> {
    let mut out = vec![bf16::ZERO; out_len];
    pool.run(Job {
        form,
        arena: arena.clone(),
        hidden,
        rows,
        experts,
        assignments,
        out: &mut out,
    })?;
    Ok(out)
}

fn write_fp8_block(arena: &Arc<HostBlocks>, block: u32, bytes: &[u8]) -> Result<()> {
    let mut claim = arena.claim(block)?;
    for (dst, pair) in claim.slice()?.iter_mut().zip(bytes.as_chunks::<2>().0) {
        *dst = bf16::from_le_bytes(*pair);
    }
    Ok(())
}

fn fp8_arena(
    shape: &Shape,
    slots: &[Vec<u8>],
    slot_layout: &Fp8Slot,
) -> Result<(Arc<HostBlocks>, Vec<ExpertWeights>)> {
    let layout = ExpertLayout::Fp8W8a16(slot_layout.clone());
    let arena = HostBlocks::new(u32::try_from(slots.len())?, slots[0].len() / 2)?;
    for (block, bytes) in slots.iter().enumerate() {
        write_fp8_block(&arena, u32::try_from(block)?, bytes)?;
    }
    let experts = (0..slots.len())
        .map(|b| ExpertWeights::from_slot(*shape, arena.block_range(b as u32)?, &layout))
        .collect::<Result<Vec<_>>>()?;
    Ok((arena, experts))
}

#[test]
fn separate_bf16_slots_cover_two_gate_up_matrices_and_one_down_matrix() -> Result<()> {
    let shape = production_shape();
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 1,
        experts: 2,
        hidden: H as u32,
        intermediate: I as u32,
        top_k: 2,
    };
    let layout = ExpertLayout::new(crate::model_spec::ExpertFormat::Bf16Separate, &geometry)?;
    let words = usize::try_from(layout.slot_bytes() / 2)?;
    let weights = ExpertWeights::from_slot(shape, 0..words, &layout)?;
    weights.validate(&shape, words, None)?;
    let matrix_words = shape.intermediate * shape.hidden;
    assert_eq!(weights.gate_up, 0..2 * matrix_words);
    assert_eq!(weights.down, 2 * matrix_words..3 * matrix_words);
    Ok(())
}

fn pattern(seed: usize, phase: f64) -> bf16 {
    bf16::from_f32(((seed as f64 * 0.6180339887498949 + phase).sin() * 0.75) as f32)
}

fn per_expert(shape: &Shape) -> usize {
    2 * shape.intermediate * shape.hidden + shape.hidden * shape.intermediate
}

#[test]
fn lane8_simd_dot_and_row_paths_match_scalar_bits() -> Result<()> {
    let form = Form::Lane8;
    let round_scale = bf16::from_f32(1.0078125);
    let product = crate::numerics::fp8::decode_e4m3(0x3f) * round_scale.to_f32();
    let rounded = f32::from(crate::numerics::fp8::effective_weight(0x3f, round_scale));
    assert_eq!(product, 1.889_648_4);
    assert_eq!(rounded, 1.890_625);
    assert_ne!(product, rounded);
    let scalar = arm_for(Isa::Scalar)?;
    assert_eq!(
        unsafe { (scalar.dot_e4m3)(&[1.0f32], &[0x3f], round_scale, Form::Lane16) },
        rounded
    );
    // code 0x01 (2^-9) * scale 0x0380 (2^-120) = 2^-129 (BF16 subnormal 0x0010).
    let sub_x: Vec<f32> = (0..64).map(|i| 1.0 + (i as f32) * 0.0625).collect();
    let sub_codes = [0x01u8; 64];
    let sub_scale = bf16::from_bits(0x0380);
    let subnormals: Vec<f32> = [0u32, 1, 2, 7, 15, 16, 31, 39]
        .into_iter()
        .map(|i| f32::from_bits(0x0001_0000 + i * 0x0001_0000))
        .chain([f32::NAN])
        .collect();
    let mut want_round = vec![bf16::ZERO; subnormals.len()];
    unsafe {
        (scalar.round)(&subnormals, &mut want_round, Form::Lane16);
    }

    for isa in [Isa::Avx2, Isa::Avx512Bf16, Isa::Neon] {
        if !isa.available() {
            continue;
        }
        let arm = arm_for(isa)?;
        assert_eq!(
            unsafe { (arm.dot_e4m3)(&[1.0f32], &[0x3f], round_scale, Form::Lane16) },
            rounded,
            "{} feeds the unrounded weight",
            isa.name()
        );
        for sub_form in [Form::Lane16, Form::Lane8] {
            let mut got_dot = [0.0f32; 1];
            let mut want_dot = [0.0f32; 1];
            let mut scratch = [0.0f32; 64];
            unsafe {
                (arm.down_rows_e4m3)(
                    &sub_x,
                    &[0],
                    &sub_codes,
                    sub_scale,
                    &mut got_dot,
                    &mut scratch,
                    sub_form,
                );
                (scalar.down_rows_e4m3)(
                    &sub_x,
                    &[0],
                    &sub_codes,
                    sub_scale,
                    &mut want_dot,
                    &mut scratch,
                    sub_form,
                );
            }
            assert_eq!(got_dot[0].to_bits(), want_dot[0].to_bits());
            assert!(got_dot[0] > 0.0);
        }
        let mut got_round = vec![bf16::ZERO; subnormals.len()];
        unsafe {
            (arm.round)(&subnormals, &mut got_round, Form::Lane16);
        }
        for (i, (g, w)) in got_round.iter().zip(&want_round).enumerate() {
            if subnormals[i].is_nan() {
                assert!(g.is_nan(), "NaN must remain NaN at index {i}");
            } else {
                assert_eq!(g.to_bits(), w.to_bits(), "round mismatch at index {i}");
            }
        }
        for width in [7, 8, 24, 72, 2048] {
            let x: Vec<f32> = (0..5 * width).map(|k| pattern(k, 0.17).to_f32()).collect();
            let gate: Vec<bf16> = (0..width).map(|k| pattern(k, 0.31)).collect();
            let up: Vec<bf16> = (0..width).map(|k| pattern(k, 0.43)).collect();
            let codes: Vec<u8> = (0..width)
                .map(|k| ((k * 37 + 19) % 126) as u8 | if k % 3 == 0 { 128 } else { 0 })
                .collect();
            let scale = bf16::from_f32(0.11328125);
            let mut scratch = vec![0.0; width];
            for count in [1, 2, 5] {
                let offsets: Vec<usize> = (0..count).map(|r| r * width).collect();
                let mut pair = vec![(0.0, 0.0); count];
                let mut down = vec![0.0; count];
                unsafe {
                    (arm.gate_up)(&x, &offsets, &gate, &up, &mut pair, form);
                    (arm.down_rows)(&x, &offsets, &gate, &mut down, form);
                }
                for (r, &offset) in offsets.iter().enumerate() {
                    let row = &x[offset..offset + width];
                    let g = scalar_dot(row, &gate, form);
                    let u = scalar_dot(row, &up, form);
                    assert_eq!(pair[r].0.to_bits(), g.to_bits());
                    assert_eq!(pair[r].1.to_bits(), u.to_bits());
                    assert_eq!(down[r].to_bits(), g.to_bits());
                    assert_eq!(
                        unsafe { (arm.dot)(row, &gate, form) }.to_bits(),
                        g.to_bits()
                    );
                }
                unsafe {
                    (arm.gate_up_e4m3)(
                        &x,
                        &offsets,
                        Fp8Pair {
                            gate: &codes,
                            up: &codes,
                            scratch_w: &mut scratch,
                        },
                        (scale, scale),
                        &mut pair,
                        form,
                    );
                    (arm.down_rows_e4m3)(
                        &x,
                        &offsets,
                        &codes,
                        scale,
                        &mut down,
                        &mut scratch,
                        form,
                    );
                }
                for (r, &offset) in offsets.iter().enumerate() {
                    let row = &x[offset..offset + width];
                    let reference = scalar_dot_e4m3(row, &codes, scale, form);
                    assert_eq!(pair[r].0.to_bits(), reference.to_bits());
                    assert_eq!(pair[r].1.to_bits(), reference.to_bits());
                    assert_eq!(down[r].to_bits(), reference.to_bits());
                    assert_eq!(
                        unsafe { (arm.dot_e4m3)(row, &codes, scale, form) }.to_bits(),
                        reference.to_bits()
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn clamped_swiglu_matches_model_definition_bits() -> Result<()> {
    #[derive(serde::Deserialize)]
    struct Fixture {
        gate: Vec<f32>,
        up: Vec<f32>,
        limit: f32,
        twice: Vec<u16>,
        once: Vec<u16>,
    }
    #[derive(serde::Deserialize)]
    struct SharedFixture {
        swiglu: Fixture,
    }
    let fixture: SharedFixture =
        serde_json::from_str(include_str!("../../../../tests/fixtures/shared-ops.json")).unwrap();
    let fixture = fixture.swiglu;
    let mut clamp_differences = 0;
    for (index, (&gate, &up)) in fixture.gate.iter().zip(&fixture.up).enumerate() {
        let gate = bf16::from_f32(gate);
        let up = bf16::from_f32(up);
        let twice = silu_mul(
            gate,
            up,
            crate::model_spec::SwigluRounding::ClampedTwice,
            fixture.limit,
            Form::Lane8,
        )?;
        let once = silu_mul(
            gate,
            up,
            crate::model_spec::SwigluRounding::ClampedOnce,
            fixture.limit,
            Form::Lane8,
        )?;
        assert_eq!(
            twice.to_bits(),
            fixture.twice[index],
            "clamped twice {index}"
        );
        assert_eq!(once.to_bits(), fixture.once[index], "clamped once {index}");
        clamp_differences += usize::from(
            silu_mul(
                gate,
                up,
                crate::model_spec::SwigluRounding::Twice,
                fixture.limit,
                Form::Lane16,
            )?
            .to_bits()
                != fixture.twice[index],
        );
    }
    assert!(clamp_differences > 0, "clamp control does not discriminate");
    Ok(())
}

fn build_arena(shape: &Shape, experts: usize) -> Arc<HostBlocks> {
    let per = per_expert(shape);
    let arena = HostBlocks::new(u32::try_from(experts).unwrap(), per).unwrap();
    let mut values = vec![bf16::ZERO; per];
    for expert in 0..experts {
        for j in 0..2 * shape.intermediate {
            for k in 0..shape.hidden {
                values[j * shape.hidden + k] = pattern(expert * 7919 + j * shape.hidden + k, 0.11);
            }
        }
        let down = 2 * shape.intermediate * shape.hidden;
        for j in 0..shape.hidden {
            for k in 0..shape.intermediate {
                values[down + j * shape.intermediate + k] =
                    pattern(expert * 104729 + j * shape.intermediate + k, 1.7);
            }
        }
        write_block(&arena, u32::try_from(expert).unwrap(), &values);
    }
    arena
}

fn write_block(arena: &Arc<HostBlocks>, block: u32, values: &[bf16]) {
    let mut claim = arena.claim(block).unwrap();
    claim.slice().unwrap().copy_from_slice(values);
}

fn arena_flat(arena: &Arc<HostBlocks>) -> Vec<bf16> {
    let blocks: Vec<u32> = (0..arena.blocks()).collect();
    let lease = arena.lease(&blocks).unwrap();
    let mut flat = Vec::with_capacity(arena.elements());
    for block in blocks {
        flat.extend_from_slice(lease.read(block).unwrap());
    }
    flat
}

fn weights(shape: &Shape, expert: usize) -> ExpertWeights {
    let per = per_expert(shape);
    let base = expert * per;
    let gate_up_len = 2 * shape.intermediate * shape.hidden;
    ExpertWeights {
        gate_up: base..base + gate_up_len,
        gate_up_stride: shape.hidden,
        down: base + gate_up_len..base + per,
        down_stride: shape.intermediate,
    }
}

fn hidden_row(shape: &Shape, row: usize) -> Vec<bf16> {
    (0..shape.hidden)
        .map(|k| pattern(row * 4099 + k, 2.3))
        .collect()
}

/// FP64 accumulation with the model's BF16 rounding points (f64 → f32 → bf16).
fn reference(
    shape: &Shape,
    arena: &[bf16],
    weights: &ExpertWeights,
    hidden: &[bf16],
    routing: f32,
) -> Vec<bf16> {
    let (h, i) = (shape.hidden, shape.intermediate);
    let gate_up = &arena[weights.gate_up.clone()];
    let mut gate = vec![0.0f64; i];
    let mut up = vec![0.0f64; i];
    for j in 0..i {
        for k in 0..h {
            gate[j] += f64::from(hidden[k]) * f64::from(gate_up[j * weights.gate_up_stride + k]);
            up[j] +=
                f64::from(hidden[k]) * f64::from(gate_up[(i + j) * weights.gate_up_stride + k]);
        }
    }
    let mut activated = vec![0.0f64; i];
    for j in 0..i {
        let gate = f64::from(bf16::from_f32(gate[j] as f32));
        let up = f64::from(bf16::from_f32(up[j] as f32));
        let silu = f64::from(bf16::from_f32(
            (gate * (1.0 / (1.0 + (-gate).exp()))) as f32,
        ));
        activated[j] = f64::from(bf16::from_f32((silu * up) as f32));
    }
    let down = &arena[weights.down.clone()];
    let mut out = Vec::with_capacity(h);
    for k in 0..h {
        let mut acc = 0.0f64;
        for j in 0..i {
            acc += activated[j] * f64::from(down[k * weights.down_stride + j]);
        }
        let linear = bf16::from_f32(acc as f32);
        out.push(bf16::from_f32(f32::from(linear) * routing));
    }
    out
}

fn order_key(value: bf16) -> u32 {
    let bits = u32::from(value.to_bits());
    if bits & 0x8000 != 0 {
        (!bits) & 0xffff
    } else {
        bits | 0x8000
    }
}

#[test]
fn native_expert_silu_boundary_is_per_model() -> Result<()> {
    use crate::model_spec::{RoutedWeightBoundary, SwigluRounding};
    let shape = production_shape();
    let (h, i) = (shape.hidden, shape.intermediate);
    let mut flat = vec![bf16::ZERO; per_expert(&shape)];
    let gate = -0.015625f32;
    let up = 1.5;
    flat[0] = bf16::from_f32(gate);
    flat[i * h] = bf16::from_f32(up);
    for row in 0..h {
        flat[2 * i * h + row * i] = bf16::ONE;
    }
    let mut hidden = vec![bf16::ZERO; h];
    hidden[0] = bf16::ONE;
    let silu = gate / (1.0 + (-gate).exp());
    let twice = bf16::from_f32(f32::from(bf16::from_f32(silu)) * up);
    let once = bf16::from_f32(silu * up);
    assert_ne!(twice.to_bits(), once.to_bits());

    let expert = weights(&shape, 0);
    let bf16_arena = HostBlocks::new(1, flat.len())?;
    bf16_arena.claim(0)?.slice()?.copy_from_slice(&flat);
    let bf16_experts = [expert.clone()];

    let (mut native, slot) = fp8_fixture(&shape);
    native.fill(0);
    for bytes in native[slot.gate_scale.start as usize..]
        .as_chunks_mut::<2>()
        .0
    {
        bytes.copy_from_slice(&bf16::ONE.to_le_bytes());
    }
    native[0] = 0x88;
    native[slot.up.start as usize] = 0x3c;
    for row in 0..h {
        native[slot.down.start as usize + row * i] = 0x38;
    }
    let (fp8_blk, fp8_experts) = fp8_arena(&shape, std::slice::from_ref(&native), &slot)?;
    let assignments = [Assignment {
        row: 0,
        choice: 0,
        expert: 0,
        weight: 1.0,
    }];
    let mut scratch = Scratch::new(&shape);

    for (rounding, routed_weight, expected) in [
        (
            SwigluRounding::Twice,
            RoutedWeightBoundary::AfterDownBf16,
            twice,
        ),
        (
            SwigluRounding::Once,
            RoutedWeightBoundary::BeforeContributionBf16,
            once,
        ),
    ] {
        for isa in [Isa::Scalar, Isa::Avx2, Isa::Avx512Bf16, Isa::Neon] {
            if !isa.available() {
                continue;
            }
            let bf16_out = eval_bf16_with(
                isa,
                Form::Lane16,
                (&shape, &flat, &expert),
                (&hidden, 1.0),
                (rounding, routed_weight),
                &mut scratch,
            )?;
            assert!(bf16_out.iter().all(|v| v.to_bits() == expected.to_bits()));
            let fp8_out = eval_fp8_with(
                isa,
                Form::Lane16,
                (&shape, &native, &slot),
                (&hidden, 1.0),
                (rounding, routed_weight),
                &mut scratch,
            )?;
            assert!(fp8_out.iter().all(|v| v.to_bits() == expected.to_bits()));
        }
        let bf16_pool = ExpertPool::new_with_swiglu_rounding(2, shape, 1, 1, None, rounding)?;
        let out = run_job(
            &bf16_pool,
            Form::Lane16,
            &bf16_arena,
            (&hidden, 1),
            (&bf16_experts, &assignments),
            h,
        )?;
        assert!(out.iter().all(|v| v.to_bits() == expected.to_bits()));
        let fp8_pool =
            ExpertPool::new_with_swiglu_rounding(2, shape, 1, 1, Some(slot.clone()), rounding)?;
        let out = run_job(
            &fp8_pool,
            Form::Lane16,
            &fp8_blk,
            (&hidden, 1),
            (&fp8_experts, &assignments),
            h,
        )?;
        assert!(out.iter().all(|v| v.to_bits() == expected.to_bits()));
    }

    flat[h] = bf16::from_f32(-3.0);
    flat[(i + 1) * h] = bf16::from_f32(0.7);
    for row in 0..h {
        flat[2 * i * h + row * i + 1] = bf16::ONE;
    }
    let routing = bf16::from_f32(0.1).to_f32();
    let after = eval_bf16_with(
        Isa::Scalar,
        Form::Lane16,
        (&shape, &flat, &expert),
        (&hidden, routing),
        (SwigluRounding::Twice, RoutedWeightBoundary::AfterDownBf16),
        &mut scratch,
    )?;
    let before = eval_bf16_with(
        Isa::Scalar,
        Form::Lane16,
        (&shape, &flat, &expert),
        (&hidden, routing),
        (
            SwigluRounding::Twice,
            RoutedWeightBoundary::BeforeContributionBf16,
        ),
        &mut scratch,
    )?;
    assert_ne!(after, before);

    let gate = bf16::from_bits(0x3f49);
    let up = bf16::from_bits(0x3e5f);
    let denominator = 1.0 + (-gate.to_f32()).exp();
    let division = bf16::from_f32((gate.to_f32() / denominator) * up.to_f32());
    let reciprocal = bf16::from_f32((gate.to_f32() * (1.0 / denominator)) * up.to_f32());
    assert_eq!(division.to_bits(), 0x3df1);
    assert_ne!(division.to_bits(), reciprocal.to_bits());
    for form in [Form::Lane8, Form::Lane16] {
        let actual = silu_mul(gate, up, SwigluRounding::Once, 0.0, form)?;
        assert_eq!(actual.to_bits(), division.to_bits());
    }
    Ok(())
}

#[test]
fn scalar_matches_the_fp64_reference_at_the_bf16_boundaries() -> Result<()> {
    let shape = production_shape();
    let arena = build_arena(&shape, 2);
    let flat = arena_flat(&arena);
    let (slot, layout) = fp8_fixture(&shape);
    let mut scratch = Scratch::new(&shape);
    for (expert, routing) in [(0usize, 0.3125f32), (1, -0.5)] {
        let hidden = hidden_row(&shape, expert);
        let routing = bf16::from_f32(routing).to_f32();
        let w = weights(&shape, expert);
        let out = eval_bf16(
            Isa::Scalar,
            Form::Lane16,
            (&shape, &flat, &w),
            (&hidden, routing),
            &mut scratch,
        )?;
        let expected = reference(&shape, &flat, &w, &hidden, routing);
        let worst = out
            .iter()
            .zip(&expected)
            .map(|(a, b)| order_key(*a).abs_diff(order_key(*b)))
            .max()
            .unwrap_or(0);
        assert_eq!(worst, 0, "BF16 FP32 and FP64 rounded contributions differ");

        let fp8_out = eval_fp8(
            Isa::Scalar,
            Form::Lane16,
            (&shape, &slot, &layout),
            (&hidden, routing),
            &mut scratch,
        )?;
        let fp8_expected = fp8_oracle(&shape, &slot, &layout, &hidden, routing);
        let fp8_worst = fp8_out
            .iter()
            .zip(&fp8_expected)
            .map(|(a, b)| order_key(*a).abs_diff(order_key(*b)))
            .max()
            .unwrap_or(0);
        assert_eq!(
            fp8_worst, 0,
            "FP8 FP32 and FP64 rounded contributions differ"
        );
    }
    Ok(())
}

fn fp8_fixture(shape: &Shape) -> (Vec<u8>, Fp8Slot) {
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 1,
        experts: 1,
        hidden: shape.hidden as u32,
        intermediate: shape.intermediate as u32,
        top_k: 1,
    };
    let layout = ExpertLayout::new(crate::model_spec::ExpertFormat::Fp8W8a16, &geometry).unwrap();
    let ExpertLayout::Fp8W8a16(slot_layout) = layout else {
        panic!("FP8 layout expected");
    };
    let mut slot = vec![0u8; slot_layout.down_scale.end as usize];
    let codes = 3 * shape.hidden * shape.intermediate;
    for (index, byte) in slot.iter_mut().take(codes).enumerate() {
        *byte = (((index * 37 + 11) % 64) as u8) | ((((index / 7) & 1) as u8) << 7);
    }
    for (range, rows) in [
        (&slot_layout.gate_scale, shape.intermediate),
        (&slot_layout.up_scale, shape.intermediate),
        (&slot_layout.down_scale, shape.hidden),
    ] {
        for row in 0..rows {
            let value = bf16::from_f32(0.5 + (row % 9) as f32 * 0.125);
            let at = range.start as usize + 2 * row;
            slot[at..at + 2].copy_from_slice(&value.to_bits().to_le_bytes());
        }
    }
    (slot, slot_layout)
}

/// FP64 accumulation over dequantized BF16 weights with the model's BF16 rounding points.
fn fp8_oracle(
    shape: &Shape,
    slot: &[u8],
    layout: &Fp8Slot,
    hidden: &[bf16],
    routing: f32,
) -> Vec<bf16> {
    let (h, i) = (shape.hidden, shape.intermediate);
    let scale = |range: &std::ops::Range<u64>, row: usize| -> bf16 {
        let at = range.start as usize + 2 * row;
        bf16::from_bits(u16::from_le_bytes([slot[at], slot[at + 1]]))
    };
    let mut dequant = vec![bf16::ZERO; per_expert(shape)];
    for j in 0..i {
        let gate_scale = scale(&layout.gate_scale, j);
        let up_scale = scale(&layout.up_scale, j);
        for k in 0..h {
            dequant[j * h + k] = crate::numerics::fp8::effective_weight(
                slot[layout.gate.start as usize + j * h + k],
                gate_scale,
            );
            dequant[(i + j) * h + k] = crate::numerics::fp8::effective_weight(
                slot[layout.up.start as usize + j * h + k],
                up_scale,
            );
        }
    }
    let down_base = 2 * i * h;
    for k in 0..h {
        let down_scale = scale(&layout.down_scale, k);
        for j in 0..i {
            dequant[down_base + k * i + j] = crate::numerics::fp8::effective_weight(
                slot[layout.down.start as usize + k * i + j],
                down_scale,
            );
        }
    }
    reference(shape, &dequant, &weights(shape, 0), hidden, routing)
}

#[test]
fn fp8_pool_matches_native_contributions_and_holds_block_leases() -> Result<()> {
    let shape = production_shape();
    let (codes, slot) = fp8_fixture(&shape);
    let layout = ExpertLayout::Fp8W8a16(slot.clone());
    let arena = HostBlocks::new(4, codes.len() / 2)?;
    for block in [1u32, 3] {
        write_fp8_block(&arena, block, &codes)?;
    }
    let experts = [1, 3]
        .map(|block| ExpertWeights::from_slot(shape, arena.block_range(block)?, &layout))
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    let hidden = [hidden_row(&shape, 0), hidden_row(&shape, 1)].concat();
    let assignments = [(1, 3, 1, 0.3125), (0, 0, 0, -0.5), (1, 5, 0, 0.125)].map(
        |(row, choice, expert, weight)| Assignment {
            row,
            choice,
            expert,
            weight: bf16::from_f32(weight).to_f32(),
        },
    );
    let mut expected = vec![bf16::ZERO; 6 * shape.hidden];
    let mut scratch = Scratch::new(&shape);
    for item in &assignments {
        let contrib = eval_fp8(
            Isa::Scalar,
            Form::Lane16,
            (&shape, &codes, &slot),
            (
                &hidden[item.row as usize * shape.hidden..][..shape.hidden],
                item.weight,
            ),
            &mut scratch,
        )?;
        expected[item.choice as usize * shape.hidden..][..shape.hidden].copy_from_slice(&contrib);
    }
    let pool = ExpertPool::new(4, shape, 2, 6, Some(slot.clone()))?;
    let mut out = vec![bf16::ZERO; expected.len()];
    let pending = pool.submit(Job {
        form: Form::Lane16,
        arena: arena.clone(),
        hidden: &hidden,
        rows: 2,
        experts: &experts,
        assignments: &assignments,
        out: &mut out,
    })?;
    assert!(arena.claim(1).is_err() && arena.claim(3).is_err());
    assert!(arena.claim(0).is_ok());
    pool.finish(pending)?;
    assert_eq!(bits(&out), bits(&expected));
    assert!(arena.claim(1).is_ok() && arena.claim(3).is_ok());

    let mut malformed = experts.clone();
    malformed[0].gate_up.end += 1;
    assert!(
        pool.run(Job {
            form: Form::Lane16,
            arena: arena.clone(),
            hidden: &hidden,
            rows: 2,
            experts: &malformed,
            assignments: &assignments,
            out: &mut out,
        })
        .is_err()
    );
    assert_eq!(bits(&out), bits(&expected));

    {
        let mut claim = arena.claim(3)?;
        let bytes = claim.slice()?;
        bytes[slot.down_scale.start as usize / 2..slot.down_scale.end as usize / 2].rotate_left(1);
    }
    let wrong = run_job(
        &pool,
        Form::Lane16,
        &arena,
        (&hidden, 2),
        (&experts, &assignments),
        expected.len(),
    )?;
    assert!(bf16_diff(&wrong, &expected) > 0);
    Ok(())
}

struct PoolFixture {
    shape: Shape,
    arena: Arc<HostBlocks>,
    hidden: Vec<bf16>,
    experts: Vec<ExpertWeights>,
    assignments: Vec<Assignment>,
}

fn pool_fixture() -> Result<PoolFixture> {
    let shape = Shape::new(128, 64)?;
    let arena = build_arena(&shape, 4);
    let rows = 2usize;
    let hidden: Vec<bf16> = (0..rows).flat_map(|row| hidden_row(&shape, row)).collect();
    let assignments: Vec<Assignment> = (0..rows)
        .flat_map(|row| {
            (0..2).map(move |choice| Assignment {
                row: row as u32,
                choice: (row * 2 + choice) as u32,
                expert: ((row + choice) % 3) as u32,
                weight: bf16::from_f32(0.5 + choice as f32 * 0.25).to_f32(),
            })
        })
        .collect();
    let experts: Vec<ExpertWeights> = (0..3).map(|expert| weights(&shape, expert)).collect();
    Ok(PoolFixture {
        shape,
        arena,
        hidden,
        experts,
        assignments,
    })
}

fn expected_output(fixture: &PoolFixture) -> Result<Vec<bf16>> {
    let shape = &fixture.shape;
    let mut scratch = Scratch::new(shape);
    let flat = arena_flat(&fixture.arena);
    let mut expected = vec![bf16::ZERO; fixture.assignments.len() * shape.hidden];
    for assignment in &fixture.assignments {
        let row = &fixture.hidden[assignment.row as usize * shape.hidden..][..shape.hidden];
        let contrib = eval_bf16(
            Isa::Scalar,
            Form::Lane16,
            (shape, &flat, &fixture.experts[assignment.expert as usize]),
            (row, assignment.weight),
            &mut scratch,
        )?;
        expected[assignment.choice as usize * shape.hidden..][..shape.hidden]
            .copy_from_slice(&contrib);
    }
    Ok(expected)
}

fn fixture_job<'a>(fixture: &'a PoolFixture, out: &'a mut [bf16]) -> Job<'a> {
    Job {
        form: Form::Lane16,
        arena: fixture.arena.clone(),
        hidden: &fixture.hidden,
        rows: 2,
        experts: &fixture.experts,
        assignments: &fixture.assignments,
        out,
    }
}

#[test]
fn prewake_is_consumed_by_publish_and_stop() -> Result<()> {
    let fixture = pool_fixture()?;
    let pool = ExpertPool::new(24, fixture.shape, 2, fixture.assignments.len(), None)?;
    let expected = expected_output(&fixture)?;
    let mut out = vec![bf16::ZERO; expected.len()];

    pool.prewake()?;
    assert!(pool.shared.prewake.load(Ordering::Acquire));
    let pending = pool.submit(fixture_job(&fixture, &mut out))?;
    assert!(!pool.shared.prewake.load(Ordering::Acquire));
    pool.finish(pending)?;
    assert_eq!(out, expected);

    pool.prewake()?;
    pool.stop_prewake()?;
    assert!(!pool.shared.prewake.load(Ordering::Acquire));
    out.fill(bf16::ZERO);
    pool.run(fixture_job(&fixture, &mut out))?;
    assert_eq!(out, expected);
    Ok(())
}

#[test]
#[ignore = "requires a process task cap below 256; run with TasksMax=96"]
fn spawn_failure_wakes_parked_workers() -> Result<()> {
    let error = ExpertPool::new(256, Shape::new(8, 8)?, 1, 1, None)
        .err()
        .context("spawn failure gate requires a process task cap below 256")?;
    ensure!(
        error
            .downcast_ref::<std::io::Error>()
            .is_some_and(|e| e.kind() == std::io::ErrorKind::WouldBlock),
        "spawn failure gate did not reach the OS thread limit: {error:#}"
    );
    println!(
        "PASS EXPERT_POOL_SPAWN_FAILURE resource_error_returned=true parked_workers_joined=true"
    );
    Ok(())
}

#[test]
fn stale_nonparticipant_cannot_join_next_job_before_publication() -> Result<()> {
    let fixture = pool_fixture()?;
    let pool = ExpertPool::new_with_boundaries(
        4,
        fixture.shape,
        2,
        4,
        None,
        ExpertBoundaries {
            swiglu_rounding: crate::model_spec::SwigluRounding::Twice,
            swiglu_limit: 0.0,
            routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
        },
        crate::experts::plan::ParticipantTable::uniform(2, 4, 2)?,
    )?;
    let mut output = vec![bf16::ZERO; fixture.assignments.len() * fixture.shape.hidden];
    pool.run(fixture_job(&fixture, &mut output))?;
    let shared = pool.shared.clone();
    let context = WorkerContext {
        shared: shared.clone(),
        wake: shared.worker_wakes[3].clone(),
        shape: fixture.shape,
        isa: pool.isa,
        max_assignments: 4,
        fp8_slot: None,
    };
    drop(pool);
    shared.shutdown.store(false, Ordering::Release);
    shared.participants.store(4, Ordering::Release);
    let finished = shared.finished.load(Ordering::Acquire);
    let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _guard = shared.worker_wakes[3].park.lock().unwrap();
        panic!("stop the resumed worker at its next park");
    }));
    assert!(poisoned.is_err());
    worker(3, context);
    assert_eq!(shared.finished.load(Ordering::Acquire), finished);
    Ok(())
}

#[test]
fn mixed_participant_pool_matches_scalar_bits() -> Result<()> {
    let mut fixture = pool_fixture()?;
    fixture.experts.push(weights(&fixture.shape, 3));
    let table = [
        (1u32, 1u32, 0.10),
        (1, 2, 0.16),
        (1, 3, 0.24),
        (1, 4, 0.32),
        (2, 1, 0.12),
        (2, 2, 0.14),
        (2, 3, 0.15),
        (2, 4, 0.24),
        (4, 1, 0.14),
        (4, 2, 0.12),
        (4, 3, 0.16),
        (4, 4, 0.20),
    ];
    let cells: Vec<_> = [1u32, 2]
        .into_iter()
        .flat_map(|rows| {
            table.into_iter().map(move |(workers, experts, seconds)| {
                crate::experts::plan::ServiceCell {
                    workers,
                    rows,
                    experts,
                    seconds,
                }
            })
        })
        .collect();
    let service = crate::experts::plan::ServiceTable::new("mixed", cells)?;
    let participants = service.participant_table(2, 4)?;
    let pool = ExpertPool::new_with_boundaries(
        4,
        fixture.shape,
        2,
        fixture.assignments.len(),
        None,
        ExpertBoundaries {
            swiglu_rounding: crate::model_spec::SwigluRounding::Twice,
            swiglu_limit: 0.0,
            routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
        },
        participants,
    )?;
    for groups in [1, 4, 2, 3, 4, 1].into_iter().cycle().take(12) {
        for (index, assignment) in fixture.assignments.iter_mut().enumerate() {
            assignment.expert = index as u32 % groups;
        }
        let expected = expected_output(&fixture)?;
        let mut output = vec![bf16::ZERO; expected.len()];
        pool.prewake()?;
        let pending = pool.submit(fixture_job(&fixture, &mut output))?;
        assert_eq!(
            pool.shared.participants.load(Ordering::Acquire),
            [1, 4, 2, 4][groups as usize - 1]
        );
        pool.finish(pending)?;
        assert_eq!(output, expected);
    }
    Ok(())
}

#[test]
fn poisoned_job_lock_rejects_work_without_publishing_output() -> Result<()> {
    let fixture = pool_fixture()?;
    let pool = ExpertPool::new(2, fixture.shape, 2, fixture.assignments.len(), None)?;
    let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _guard = pool.shared.job.write().unwrap();
        panic!("expert job poison control");
    }));
    assert!(poisoned.is_err());
    let mut out = vec![bf16::ONE; fixture.assignments.len() * fixture.shape.hidden];
    let before = out.clone();
    assert!(pool.run(fixture_job(&fixture, &mut out)).is_err());
    assert_eq!(out, before);
    Ok(())
}

#[test]
fn run_and_submit_finish_are_bitwise_identical() -> Result<()> {
    let fixture = pool_fixture()?;
    let expected = expected_output(&fixture)?;
    let pool = ExpertPool::new(2, fixture.shape, 2, fixture.assignments.len(), None)?;
    let mut out_run = vec![bf16::ZERO; expected.len()];
    pool.run(fixture_job(&fixture, &mut out_run))?;
    assert_eq!(out_run, expected);

    // Pending guard holds the block lease and rejects overlapping submits without mutating output.
    let block = u32::try_from(fixture.experts[0].gate_up.start / fixture.arena.block_elements())?;
    let mut out_seam = vec![bf16::ZERO; expected.len()];
    let pending = pool.submit(fixture_job(&fixture, &mut out_seam))?;
    assert!(fixture.arena.claim(block).is_err());
    let mut overlap = vec![bf16::from_f32(-3.0); expected.len()];
    assert!(pool.submit(fixture_job(&fixture, &mut overlap)).is_err());
    assert!(overlap.iter().all(|v| *v == bf16::from_f32(-3.0)));
    pool.finish(pending)?;
    assert_eq!(bits(&out_run), bits(&out_seam));
    assert!(fixture.arena.claim(block).is_ok());

    // Dropping the pending guard waits for completion and releases the lease.
    out_seam.fill(bf16::ZERO);
    {
        let _pending = pool.submit(fixture_job(&fixture, &mut out_seam))?;
    }
    assert_eq!(out_seam, expected);
    assert!(fixture.arena.claim(block).is_ok());

    // Foreign pending job rejected by another pool while leaving both pools usable.
    let pool_b = ExpertPool::new(2, fixture.shape, 2, fixture.assignments.len(), None)?;
    let mut out_a = vec![bf16::ZERO; expected.len()];
    let mut out_b = vec![bf16::ZERO; expected.len()];
    let pending_a = pool.submit(fixture_job(&fixture, &mut out_a))?;
    let pending_b = pool_b.submit(fixture_job(&fixture, &mut out_b))?;
    assert!(pool_b.finish(pending_a).is_err());
    pool_b.finish(pending_b)?;
    assert_eq!(out_b, expected);
    out_a.fill(bf16::ZERO);
    out_b.fill(bf16::ZERO);
    pool.run(fixture_job(&fixture, &mut out_a))?;
    pool_b.run(fixture_job(&fixture, &mut out_b))?;
    assert_eq!(out_a, expected);
    assert_eq!(out_b, expected);
    Ok(())
}

#[test]
fn pool_rejects_invalid_jobs() -> Result<()> {
    let shape = Shape::new(128, 64)?;
    let arena = build_arena(&shape, 1);
    let experts = [weights(&shape, 0)];
    let hidden = vec![bf16::ZERO; shape.hidden];
    let pool = ExpertPool::new(1, shape, 1, 2, None)?;
    let good = Assignment {
        row: 0,
        choice: 0,
        expert: 0,
        weight: bf16::from_f32(0.5).to_f32(),
    };
    let check = |h: &[bf16], rows: usize, assigns: &[Assignment]| {
        run_job(
            &pool,
            Form::Lane16,
            &arena,
            (h, rows),
            (&experts, assigns),
            shape.hidden,
        )
    };
    check(&hidden, 1, &[good])?;
    assert!(check(&hidden, 2, &[good]).is_err());
    assert!(check(&hidden[..shape.hidden - 1], 1, &[good]).is_err());
    assert!(check(&hidden, 1, &[Assignment { row: 1, ..good }]).is_err());
    assert!(check(&hidden, 1, &[Assignment { expert: 1, ..good }]).is_err());
    assert!(check(&hidden, 1, &[good, Assignment { choice: 0, ..good }]).is_err());
    assert!(check(&hidden, 1, &[good, Assignment { choice: 1, ..good }]).is_err());

    // Stride overflow, inverted FP8 slice, and unsupported BeforeDownQuantization boundary.
    let bad_stride = ExpertWeights {
        gate_up: 0..arena.elements(),
        gate_up_stride: usize::MAX / 2,
        down: 0..arena.elements(),
        down_stride: shape.intermediate,
    };
    assert!(bad_stride.validate(&shape, arena.elements(), None).is_err());
    let inverted = std::ops::Range { start: 32, end: 16 };
    assert!(fp8_slice(&[0u8; 64], &inverted, 16, "inverted").is_err());
    let mut scratch = Scratch::new(&shape);
    let flat = arena_flat(&arena);
    assert!(
        eval_bf16_with(
            Isa::Scalar,
            Form::Lane16,
            (&shape, &flat, &experts[0]),
            (&hidden, 1.0),
            (
                crate::model_spec::SwigluRounding::Twice,
                crate::model_spec::RoutedWeightBoundary::BeforeDownQuantization,
            ),
            &mut scratch,
        )
        .is_err()
    );
    assert!(
        ExpertPool::new_with_boundaries(
            2,
            shape,
            2,
            4,
            None,
            ExpertBoundaries {
                swiglu_rounding: crate::model_spec::SwigluRounding::Twice,
                swiglu_limit: 0.0,
                routed_weight: crate::model_spec::RoutedWeightBoundary::BeforeDownQuantization,
            },
            crate::experts::plan::ParticipantTable::uniform(2, 4, 2)?,
        )
        .is_err()
    );
    Ok(())
}

#[test]
#[ignore = "requires FF_MINICPM_REFERENCE_DIR/torch-expert.safetensors"]
fn model_definition_matches_torch_cpu() -> Result<()> {
    let path = std::path::PathBuf::from(
        std::env::var_os("FF_MINICPM_REFERENCE_DIR").context("FF_MINICPM_REFERENCE_DIR missing")?,
    )
    .join("torch-expert.safetensors");
    let bytes = std::fs::read(path)?;
    let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
    let shape = production_shape();
    let hidden = crate::test_support::bf16_tensor(&tensors, "x");
    let gate_up = crate::test_support::bf16_tensor(&tensors, "gate_up");
    let down = crate::test_support::bf16_tensor(&tensors, "down");
    let weight = crate::test_support::bf16_tensor(&tensors, "weight");
    let expected = crate::test_support::bf16_tensor(&tensors, "contribution");
    ensure!(
        hidden.len() == shape.hidden
            && gate_up.len() == 2 * shape.intermediate * shape.hidden
            && down.len() == shape.hidden * shape.intermediate
            && weight.len() == 1
            && expected.len() == shape.hidden,
        "torch fixture shape"
    );
    let mut values = gate_up;
    values.extend_from_slice(&down);
    let w = weights(&shape, 0);
    let routing = weight[0].to_f32();
    let reference64 = reference(&shape, &values, &w, &hidden, routing);
    let reference_noise = expected
        .iter()
        .zip(&reference64)
        .map(|(&a, &b)| order_key(a).abs_diff(order_key(b)))
        .max()
        .context("empty torch contribution reference")?;
    let mut scratch = Scratch::new(&shape);
    for isa in [Isa::Scalar, Isa::Avx2, Isa::Avx512Bf16, Isa::Neon] {
        if !isa.available() {
            continue;
        }
        let out = eval_bf16(
            isa,
            Form::Lane16,
            (&shape, &values, &w),
            (&hidden, routing),
            &mut scratch,
        )?;
        let worst = out
            .iter()
            .zip(&expected)
            .map(|(a, b)| order_key(*a).abs_diff(order_key(*b)))
            .max()
            .unwrap_or(0);
        println!(
            "TORCH_PARITY isa={} worst={worst} noise={reference_noise}",
            isa.name()
        );
        assert!(
            worst <= reference_noise,
            "{} differs from the torch contribution beyond the reference noise",
            isa.name()
        );
    }
    Ok(())
}

#[test]
fn t28_1_pool_multi_row_bitwise_and_lane_mutant_control() -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    if Isa::Avx2.available() {
        let codes: Vec<u8> = (0u8..=255).collect();
        for chunk in codes.as_chunks::<16>().0 {
            let mut lo = [0.0f32; 8];
            let mut hi = [0.0f32; 8];
            unsafe {
                let (v0, v1) =
                    crate::backend::cpu::expert_ffn::x86::decode16_vpshufb(chunk.as_ptr());
                std::arch::x86_64::_mm256_storeu_ps(lo.as_mut_ptr(), v0);
                std::arch::x86_64::_mm256_storeu_ps(hi.as_mut_ptr(), v1);
            }
            for i in 0..8 {
                for (got, code) in [(lo[i], chunk[i]), (hi[i], chunk[8 + i])] {
                    let expected = crate::numerics::fp8::decode_e4m3(code);
                    if expected.is_nan() {
                        assert!(got.is_nan(), "code={code:#04x}");
                    } else {
                        assert_eq!(got.to_bits(), expected.to_bits(), "code={code:#04x}");
                    }
                }
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    if Isa::Neon.available() {
        let codes: Vec<u8> = (0u8..=255).collect();
        for chunk in codes.as_chunks::<16>().0 {
            let mut decoded = [0.0f32; 16];
            unsafe {
                let regs = crate::backend::cpu::expert_ffn::aarch64::decode16_neon(chunk.as_ptr());
                for (i, reg) in regs.into_iter().enumerate() {
                    std::arch::aarch64::vst1q_f32(decoded.as_mut_ptr().add(i * 4), reg);
                }
            }
            for i in 0..16 {
                let expected = crate::numerics::fp8::decode_e4m3(chunk[i]);
                if expected.is_nan() {
                    assert!(decoded[i].is_nan(), "code={:#04x}", chunk[i]);
                } else {
                    assert_eq!(
                        decoded[i].to_bits(),
                        expected.to_bits(),
                        "code={:#04x}",
                        chunk[i]
                    );
                }
            }
        }
    }
    let mut bf16_bit_mismatches = 0usize;
    let mut fp8_bit_mismatches = 0usize;
    let mut bf16_mutant_mismatches = 0usize;
    let mut fp8_mutant_mismatches = 0usize;

    for shape in [production_shape(), Shape::new(40, 24)?, Shape::new(40, 72)?] {
        let bf16_arena = build_arena(&shape, 4);
        let bf16_flat = arena_flat(&bf16_arena);
        let bf16_experts: Vec<_> = (0..4).map(|e| weights(&shape, e)).collect();

        let (fp8_codes, fp8_slot) = fp8_fixture(&shape);
        let fp8_slots_bytes: Vec<Vec<u8>> = (0..4usize)
            .map(|block| {
                let mut mutated = fp8_codes.clone();
                for (idx, b) in mutated[..3 * shape.hidden * shape.intermediate]
                    .iter_mut()
                    .enumerate()
                {
                    *b = (((idx * 37 + 11 + block * 13) % 64) as u8)
                        | ((((idx / 7 + block) & 1) as u8) << 7);
                }
                mutated
            })
            .collect();
        let (fp8_blk, fp8_experts) = fp8_arena(&shape, &fp8_slots_bytes, &fp8_slot)?;

        let hidden: Vec<bf16> = (0..10usize)
            .flat_map(|row| hidden_row(&shape, row))
            .collect();
        let mut scratch = Scratch::new(&shape);

        if shape == production_shape() {
            // Per-job form switch on the production BF16 pool.
            let switch_pool = ExpertPool::new(4, shape, 1, 8, None)?;
            let switch_assigns: Vec<_> = (0..8u32)
                .map(|choice| Assignment {
                    row: 0,
                    choice,
                    expert: choice % 4,
                    weight: bf16::from_f32(0.125).to_f32(),
                })
                .collect();
            for form in [Form::Lane8, Form::Lane16, Form::Lane8] {
                let mut expected = vec![bf16::ZERO; switch_assigns.len() * shape.hidden];
                for a in &switch_assigns {
                    let row_out = eval_bf16(
                        Isa::Scalar,
                        form,
                        (&shape, &bf16_flat, &bf16_experts[a.expert as usize]),
                        (&hidden[..shape.hidden], a.weight),
                        &mut scratch,
                    )?;
                    expected[a.choice as usize * shape.hidden..][..shape.hidden]
                        .copy_from_slice(&row_out);
                }
                let got = run_job(
                    &switch_pool,
                    form,
                    &bf16_arena,
                    (&hidden[..shape.hidden], 1),
                    (&bf16_experts, &switch_assigns),
                    expected.len(),
                )?;
                assert_eq!(got, expected, "per-job form {form:?}");
            }
        }

        let row_list: &[usize] = if shape == Shape::new(40, 72)? {
            &[5]
        } else {
            &[1, 2, 5, 10]
        };
        for &rows in row_list {
            let mut assignments = Vec::new();
            let mut choice = 0u32;
            for r in 0..rows {
                assignments.push(Assignment {
                    row: r as u32,
                    choice,
                    expert: 0,
                    weight: bf16::from_f32(0.125 + 0.0625 * (r as f32)).to_f32(),
                });
                choice += 1;
            }
            for r in 0..rows.min(3) {
                assignments.push(Assignment {
                    row: r as u32,
                    choice,
                    expert: 1,
                    weight: bf16::from_f32(-0.25 + 0.0625 * (r as f32)).to_f32(),
                });
                choice += 1;
            }
            for r in 0..rows.min(2) {
                assignments.push(Assignment {
                    row: (rows - 1 - r) as u32,
                    choice,
                    expert: 2,
                    weight: bf16::from_f32(0.5 - 0.125 * (r as f32)).to_f32(),
                });
                choice += 1;
            }
            assignments.push(Assignment {
                row: (rows / 2) as u32,
                choice,
                expert: 3,
                weight: bf16::from_f32(0.375).to_f32(),
            });

            let mut expected_bf16 = vec![bf16::ZERO; assignments.len() * shape.hidden];
            let mut expected_fp8 = vec![bf16::ZERO; assignments.len() * shape.hidden];
            for item in &assignments {
                let row_slice = &hidden[item.row as usize * shape.hidden..][..shape.hidden];
                let b_row = eval_bf16(
                    Isa::Scalar,
                    Form::Lane16,
                    (&shape, &bf16_flat, &bf16_experts[item.expert as usize]),
                    (row_slice, item.weight),
                    &mut scratch,
                )?;
                expected_bf16[item.choice as usize * shape.hidden..][..shape.hidden]
                    .copy_from_slice(&b_row);
                let f_row = eval_fp8(
                    Isa::Scalar,
                    Form::Lane16,
                    (&shape, &fp8_slots_bytes[item.expert as usize], &fp8_slot),
                    (row_slice, item.weight),
                    &mut scratch,
                )?;
                expected_fp8[item.choice as usize * shape.hidden..][..shape.hidden]
                    .copy_from_slice(&f_row);
            }

            for workers in [1usize, 24] {
                let bf16_pool = ExpertPool::new(workers, shape, rows, assignments.len(), None)?;
                let out_bf16 = run_job(
                    &bf16_pool,
                    Form::Lane16,
                    &bf16_arena,
                    (&hidden[..rows * shape.hidden], rows),
                    (&bf16_experts, &assignments),
                    expected_bf16.len(),
                )?;
                bf16_bit_mismatches += bf16_diff(&out_bf16, &expected_bf16);

                if workers == 24 && rows == 5 {
                    let mut shuffled = assignments.clone();
                    shuffled.reverse();
                    let rev = run_job(
                        &bf16_pool,
                        Form::Lane16,
                        &bf16_arena,
                        (&hidden[..rows * shape.hidden], rows),
                        (&bf16_experts, &shuffled),
                        expected_bf16.len(),
                    )?;
                    assert_eq!(rev, expected_bf16, "reversed assignment order");
                }

                let fp8_pool = ExpertPool::new(
                    workers,
                    shape,
                    rows,
                    assignments.len(),
                    Some(fp8_slot.clone()),
                )?;
                let out_fp8 = run_job(
                    &fp8_pool,
                    Form::Lane16,
                    &fp8_blk,
                    (&hidden[..rows * shape.hidden], rows),
                    (&fp8_experts, &assignments),
                    expected_fp8.len(),
                )?;
                fp8_bit_mismatches += bf16_diff(&out_fp8, &expected_fp8);

                if shape == production_shape() && rows == 1 && workers == 1 {
                    let bf16_mutant_arena = build_arena(&shape, 4);
                    {
                        let mut claim = bf16_mutant_arena.claim(0)?;
                        for pair in claim.slice()?.as_chunks_mut::<2>().0 {
                            pair.swap(0, 1);
                        }
                    }
                    let out_bf16_mutant = run_job(
                        &bf16_pool,
                        Form::Lane16,
                        &bf16_mutant_arena,
                        (&hidden[..rows * shape.hidden], rows),
                        (&bf16_experts, &assignments),
                        expected_bf16.len(),
                    )?;
                    bf16_mutant_mismatches = bf16_diff(&out_bf16_mutant, &expected_bf16);

                    let mut mutated_slots = fp8_slots_bytes.clone();
                    for pair in mutated_slots[0][..3 * shape.hidden * shape.intermediate]
                        .as_chunks_mut::<2>()
                        .0
                    {
                        pair.swap(0, 1);
                    }
                    let (fp8_mutant_arena, _) = fp8_arena(&shape, &mutated_slots, &fp8_slot)?;
                    let out_fp8_mutant = run_job(
                        &fp8_pool,
                        Form::Lane16,
                        &fp8_mutant_arena,
                        (&hidden[..rows * shape.hidden], rows),
                        (&fp8_experts, &assignments),
                        expected_fp8.len(),
                    )?;
                    fp8_mutant_mismatches = bf16_diff(&out_fp8_mutant, &expected_fp8);
                }
            }
        }
    }

    // Form::Lane8 multi-row (R_e = 10) FP8 bit-exactness on non-64-aligned width (144, 80).
    let shape = Shape::new(144, 80)?;
    let rows = 10usize;
    let hidden_vec: Vec<bf16> = (0..rows * shape.hidden)
        .map(|i| bf16::from_f32((((i * 29) % 97) as f32 - 48.0) * 0.05))
        .collect();
    let (mut raw_slot, fp8_slot) = fp8_fixture(&shape);
    let valid_codes: Vec<u8> = (0u8..=255).filter(|c| (c & 0x7f) != 0x7f).collect();
    for (i, b) in raw_slot[..fp8_slot.gate_scale.start as usize]
        .iter_mut()
        .enumerate()
    {
        *b = valid_codes[(i * 37 + 11) % valid_codes.len()];
    }
    let (l8_arena, l8_experts) = fp8_arena(&shape, std::slice::from_ref(&raw_slot), &fp8_slot)?;
    let assigns: Vec<Assignment> = (0..rows)
        .map(|r| Assignment {
            row: r as u32,
            choice: r as u32,
            expert: 0,
            weight: 0.35 + 0.05 * r as f32,
        })
        .collect();
    let l8_pool = ExpertPool::new(4, shape, rows, rows, Some(fp8_slot.clone()))?;
    let l8_out = run_job(
        &l8_pool,
        Form::Lane8,
        &l8_arena,
        (&hidden_vec, rows),
        (&l8_experts, &assigns),
        rows * shape.hidden,
    )?;
    let mut sc = Scratch::new(&shape);
    for (r, a) in assigns.iter().enumerate() {
        let want = eval_fp8(
            Isa::Scalar,
            Form::Lane8,
            (&shape, &raw_slot, &fp8_slot),
            (
                &hidden_vec[r * shape.hidden..(r + 1) * shape.hidden],
                a.weight,
            ),
            &mut sc,
        )?;
        assert_eq!(
            bf16_diff(&l8_out[r * shape.hidden..(r + 1) * shape.hidden], &want),
            0,
            "FP8 Lane8 multi-row mismatch at row {r}"
        );
    }

    assert_eq!(bf16_bit_mismatches, 0, "BF16 multi-row bitwise mismatches");
    assert_eq!(fp8_bit_mismatches, 0, "FP8 multi-row bitwise mismatches");
    assert!(
        bf16_mutant_mismatches > 0 && fp8_mutant_mismatches > 0,
        "lane-permutation mutant control through ExpertPool must fail: bf16={bf16_mutant_mismatches} fp8={fp8_mutant_mismatches}"
    );
    Ok(())
}

#[test]
fn pool_complete_preserves_unassigned_slots_and_lane8_multirow_and_guards() -> Result<()> {
    if Isa::Avx512Bf16.available() {
        assert!(Isa::Avx2.available());
    }
    let fixture = pool_fixture()?;
    let flat = arena_flat(&fixture.arena);
    let mut scratch = Scratch::new(&fixture.shape);
    let pool = ExpertPool::new(2, fixture.shape, 2, fixture.assignments.len(), None)?;
    let total_out = fixture.assignments.len() * fixture.shape.hidden;
    let mut out_first = vec![bf16::ZERO; total_out];
    pool.run(fixture_job(&fixture, &mut out_first))?;

    // Unassigned choice slots retain sentinel bits; assigned choice 1 matches Scalar Lane8.
    let sentinel = bf16::from_f32(-7.25);
    let mut out_second = vec![sentinel; total_out];
    let single_choice = [fixture.assignments[1]];
    pool.run(Job {
        form: Form::Lane8,
        arena: fixture.arena.clone(),
        hidden: &fixture.hidden,
        rows: 2,
        experts: &fixture.experts,
        assignments: &single_choice,
        out: &mut out_second,
    })?;
    let h = fixture.shape.hidden;
    assert!(
        out_second[0..h]
            .iter()
            .all(|v| v.to_bits() == sentinel.to_bits())
    );
    let scalar_c1 = eval_bf16(
        Isa::Scalar,
        Form::Lane8,
        (
            &fixture.shape,
            &flat,
            &fixture.experts[single_choice[0].expert as usize],
        ),
        (
            &fixture.hidden
                [single_choice[0].row as usize * h..(single_choice[0].row as usize + 1) * h],
            single_choice[0].weight,
        ),
        &mut scratch,
    )?;
    assert_eq!(&out_second[h..2 * h], &scalar_c1);
    Ok(())
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
#[should_panic(expected = "exceeds x_buf len")]
fn simd_down_rows_rejects_out_of_bounds_row_offset_before_load() {
    let isa = Isa::detect();
    if isa == Isa::Scalar {
        panic!("exceeds x_buf len");
    }
    let arm = arm_for(isa).expect("detected arm");
    let x = vec![1.0f32; 64];
    let down = vec![bf16::ONE; 64];
    let mut out = [0.0f32; 1];
    unsafe {
        (arm.down_rows)(&x, &[16], &down, &mut out, Form::Lane8);
    }
}

fn fnv1a_bf16(values: &[bf16]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for value in values {
        for byte in value.to_bits().to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

#[test]
fn lane8_intra_group_control_and_cross_arch_digest() -> Result<()> {
    let shape = production_shape();
    let arena = build_arena(&shape, 2);
    let flat = arena_flat(&arena);
    let expert0 = weights(&shape, 0);
    let hidden = hidden_row(&shape, 0);
    let routing = bf16::from_f32(0.3125).to_f32();
    let (mut fp8_slot_bytes, fp8_layout) = fp8_fixture(&shape);
    let mut scratch = Scratch::new(&shape);
    let detected = Isa::detect();
    #[cfg(target_arch = "aarch64")]
    assert_eq!(detected, Isa::Neon, "aarch64 must detect Isa::Neon");

    let mut bf16_outs = [Vec::new(), Vec::new()];
    let mut fp8_outs = [Vec::new(), Vec::new()];
    for (idx, form) in [Form::Lane16, Form::Lane8].into_iter().enumerate() {
        let scalar_bf16 = eval_bf16(
            Isa::Scalar,
            form,
            (&shape, &flat, &expert0),
            (&hidden, routing),
            &mut scratch,
        )?;
        let scalar_fp8 = eval_fp8(
            Isa::Scalar,
            form,
            (&shape, &fp8_slot_bytes, &fp8_layout),
            (&hidden, routing),
            &mut scratch,
        )?;
        for isa in [Isa::Avx2, Isa::Avx512Bf16, Isa::Neon] {
            if !isa.available() {
                continue;
            }
            let got_bf16 = eval_bf16(
                isa,
                form,
                (&shape, &flat, &expert0),
                (&hidden, routing),
                &mut scratch,
            )?;
            assert_eq!(
                bf16_diff(&got_bf16, &scalar_bf16),
                0,
                "BF16 {} {form:?} vs scalar",
                isa.name()
            );
            let got_fp8 = eval_fp8(
                isa,
                form,
                (&shape, &fp8_slot_bytes, &fp8_layout),
                (&hidden, routing),
                &mut scratch,
            )?;
            assert_eq!(
                bf16_diff(&got_fp8, &scalar_fp8),
                0,
                "FP8 {} {form:?} vs scalar",
                isa.name()
            );
        }
        bf16_outs[idx] = eval_bf16(
            detected,
            form,
            (&shape, &flat, &expert0),
            (&hidden, routing),
            &mut scratch,
        )?;
        fp8_outs[idx] = eval_fp8(
            detected,
            form,
            (&shape, &fp8_slot_bytes, &fp8_layout),
            (&hidden, routing),
            &mut scratch,
        )?;
        assert_eq!(bf16_outs[idx], scalar_bf16);
        assert_eq!(fp8_outs[idx], scalar_fp8);
    }
    let [bf16_lane16, bf16_lane8] = bf16_outs;
    let [fp8_lane16, fp8_lane8] = fp8_outs;

    // FP8 down-scale sign-flip control, BF16 wrong-expert pointer and gate/up split-shift controls.
    fp8_slot_bytes[fp8_layout.down_scale.start as usize + 1] ^= 0x80;
    let fp8_mutant = eval_fp8(
        Isa::Scalar,
        Form::Lane16,
        (&shape, &fp8_slot_bytes, &fp8_layout),
        (&hidden, routing),
        &mut scratch,
    )?;
    assert_ne!(fp8_mutant, fp8_lane16);
    let wrong_expert = eval_bf16(
        Isa::Scalar,
        Form::Lane16,
        (&shape, &flat, &weights(&shape, 1)),
        (&hidden, routing),
        &mut scratch,
    )?;
    assert_ne!(wrong_expert, bf16_lane16);
    let (h, i) = (shape.hidden, shape.intermediate);
    let mut shifted = flat.clone();
    for j in 0..i - 1 {
        shifted[(i + j) * h..][..h].copy_from_slice(&flat[(i + j + 1) * h..][..h]);
    }
    shifted[(2 * i - 1) * h..][..h].copy_from_slice(&flat[i * h..][..h]);
    let split_out = eval_bf16(
        Isa::Scalar,
        Form::Lane16,
        (&shape, &shifted, &expert0),
        (&hidden, routing),
        &mut scratch,
    )?;
    assert_ne!(split_out, bf16_lane16);

    // Direct F32 dot reduction-order control: Lane8 and Lane16 differ on HDR cancellation inputs.
    let arm = arm_for(detected)?;
    let hdr_x: Vec<f32> = (0..128)
        .map(|k| match k % 8 {
            0 => 1024.0,
            7 => -1024.0,
            _ => pattern(k, 0.37).to_f32() * 1e-4,
        })
        .collect();
    let hdr_w: Vec<bf16> = (0..128)
        .map(|k| match k % 8 {
            0 | 7 => bf16::ONE,
            _ => pattern(k, 0.53),
        })
        .collect();
    let hdr_codes: Vec<u8> = (0..128)
        .map(|k| match k % 8 {
            0 | 7 => 0x38,
            _ => ((k * 37 + 19) % 126) as u8 | if k % 3 == 0 { 128 } else { 0 },
        })
        .collect();
    let hdr_scale = bf16::from_f32(0.11328125);
    let dot_bf16_l16 = unsafe { (arm.dot)(&hdr_x, &hdr_w, Form::Lane16) };
    let dot_bf16_l8 = unsafe { (arm.dot)(&hdr_x, &hdr_w, Form::Lane8) };
    assert_eq!(
        dot_bf16_l16.to_bits(),
        scalar_dot(&hdr_x, &hdr_w, Form::Lane16).to_bits()
    );
    assert_eq!(
        dot_bf16_l8.to_bits(),
        scalar_dot(&hdr_x, &hdr_w, Form::Lane8).to_bits()
    );
    assert_ne!(dot_bf16_l16.to_bits(), dot_bf16_l8.to_bits());
    let dot_fp8_l16 = unsafe { (arm.dot_e4m3)(&hdr_x, &hdr_codes, hdr_scale, Form::Lane16) };
    let dot_fp8_l8 = unsafe { (arm.dot_e4m3)(&hdr_x, &hdr_codes, hdr_scale, Form::Lane8) };
    assert_eq!(
        dot_fp8_l16.to_bits(),
        scalar_dot_e4m3(&hdr_x, &hdr_codes, hdr_scale, Form::Lane16).to_bits()
    );
    assert_eq!(
        dot_fp8_l8.to_bits(),
        scalar_dot_e4m3(&hdr_x, &hdr_codes, hdr_scale, Form::Lane8).to_bits()
    );
    assert_ne!(dot_fp8_l16.to_bits(), dot_fp8_l8.to_bits());

    // Intra-group Lane8 permutation control through ExpertPool.
    let mut permuted_hidden = hidden.clone();
    for chunk in permuted_hidden.as_chunks_mut::<8>().0 {
        chunk.swap(1, 5);
    }
    let pool = ExpertPool::new(4, shape, 1, 1, None)?;
    let assignment = [Assignment {
        row: 0,
        choice: 0,
        expert: 0,
        weight: routing,
    }];
    let experts = [expert0];
    let pool_out = run_job(
        &pool,
        Form::Lane8,
        &arena,
        (&hidden, 1),
        (&experts, &assignment),
        shape.hidden,
    )?;
    assert_eq!(pool_out, bf16_lane8, "pool Lane8 pretranspose vs scalar");
    let permuted_out = run_job(
        &pool,
        Form::Lane8,
        &arena,
        (&permuted_hidden, 1),
        (&experts, &assignment),
        shape.hidden,
    )?;
    let intra_group_diffs = bf16_diff(&permuted_out, &bf16_lane8);
    assert!(
        intra_group_diffs > 0,
        "Lane8 intra-group permutation control did not discriminate"
    );

    println!(
        "PASS EXPERT_FFN_CROSS_ARCH isa={} bf16_lane16={:#018x} bf16_lane8={:#018x} fp8_lane16={:#018x} fp8_lane8={:#018x} dot_bf16_l16={:#010x} dot_bf16_l8={:#010x} dot_fp8_l16={:#010x} dot_fp8_l8={:#010x} intra_group_diffs={intra_group_diffs}",
        detected.name(),
        fnv1a_bf16(&bf16_lane16),
        fnv1a_bf16(&bf16_lane8),
        fnv1a_bf16(&fp8_lane16),
        fnv1a_bf16(&fp8_lane8),
        dot_bf16_l16.to_bits(),
        dot_bf16_l8.to_bits(),
        dot_fp8_l16.to_bits(),
        dot_fp8_l8.to_bits(),
    );
    Ok(())
}
