use super::*;

const H: usize = 2048;
const I: usize = 512;

fn production_shape() -> Shape {
    Shape::new(H, I).unwrap()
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
    for isa in [Isa::Avx2, Isa::Avx512Bf16, Isa::Neon] {
        if !isa.available() {
            println!("LANE8_CPU_UNAVAILABLE isa={}", isa.name());
            continue;
        }
        let arm = arm_for(isa)?;
        for width in [1, 7, 8, 24, 40, 64, 72, 128, 2048, 4096] {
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
        println!(
            "PASS LANE8_CPU_SIMD isa={} widths=1,7,8,24,40,64,72,128,2048,4096 rows=1,2,5 formats=bf16,fp8 bit_mismatches=0",
            isa.name()
        );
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
        serde_json::from_str(include_str!("../../tests/data/shared-ops.json")).unwrap();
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
    let expected = twice;
    let expert = weights(&shape, 0);
    let mut scratch = Scratch::new(&shape);
    let mut output = vec![bf16::ZERO; h];
    let mut mismatches = 0;
    for isa in [Isa::Scalar, Isa::Avx2, Isa::Avx512Bf16, Isa::Neon] {
        if !isa.available() {
            continue;
        }
        contribution(
            isa,
            Contribution {
                form: Form::Lane16,
                shape: &shape,
                arena: &flat,
                weights: &expert,
                hidden: &hidden,
                routing: 1.0,

                rounding: crate::model_spec::SwigluRounding::Twice,
                limit: 0.0,
                routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
            },
            &mut output,
            &mut scratch,
        )?;
        let count = output
            .iter()
            .filter(|v| v.to_bits() != expected.to_bits())
            .count();
        println!(
            "expert_silu_boundary arm={} bit_mismatches={count}",
            isa.name()
        );
        mismatches += count;
    }
    let arena = HostBlocks::new(1, flat.len())?;
    arena.claim(0)?.slice()?.copy_from_slice(&flat);
    let pool = ExpertPool::new(2, shape, 1, 1, None)?;
    let assignments = [Assignment {
        row: 0,
        choice: 0,
        expert: 0,
        weight: 1.0,
    }];
    let experts = [expert.clone()];
    let pending = pool.submit(Job {
        form: Form::Lane16,
        arena,
        hidden: &hidden,
        rows: 1,
        experts: &experts,
        assignments: &assignments,
        out: &mut output,
    })?;
    pool.finish(pending)?;
    let count = output
        .iter()
        .filter(|v| v.to_bits() != expected.to_bits())
        .count();
    println!("expert_silu_boundary arm=pool bit_mismatches={count}");
    assert_eq!(mismatches + count, 0);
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
    for isa in [Isa::Scalar, Isa::Avx2, Isa::Avx512Bf16, Isa::Neon] {
        if !isa.available() {
            continue;
        }
        fp8_contribution(
            isa,
            Fp8Contribution {
                form: Form::Lane16,
                shape: &shape,
                slot: &native,
                slot_layout: &slot,
                hidden: &hidden,
                routing: 1.0,

                rounding: crate::model_spec::SwigluRounding::Twice,
                limit: 0.0,
                routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
            },
            &mut output,
            &mut scratch,
        )?;
        assert!(output.iter().all(|v| v.to_bits() == expected.to_bits()));
        println!(
            "expert_silu_boundary arm=fp8_{} bit_mismatches=0",
            isa.name()
        );
    }
    let arena = HostBlocks::new(1, native.len() / 2)?;
    {
        let mut claim = arena.claim(0)?;
        for (value, bytes) in claim.slice()?.iter_mut().zip(native.as_chunks::<2>().0) {
            *value = bf16::from_le_bytes(*bytes);
        }
    }
    let layout = ExpertLayout::Fp8W8a16(slot.clone());
    let experts = [ExpertWeights::from_slot(
        shape,
        arena.block_range(0)?,
        &layout,
    )?];
    let pool = ExpertPool::new(2, shape, 1, 1, Some(slot.clone()))?;
    pool.run(Job {
        form: Form::Lane16,
        arena,
        hidden: &hidden,
        rows: 1,
        experts: &experts,
        assignments: &assignments,
        out: &mut output,
    })?;
    assert!(output.iter().all(|v| v.to_bits() == expected.to_bits()));
    println!("expert_silu_boundary arm=fp8_pool bit_mismatches=0");
    let expected = once;
    for isa in [Isa::Scalar, Isa::Avx2, Isa::Avx512Bf16, Isa::Neon] {
        if !isa.available() {
            continue;
        }
        contribution(
            isa,
            Contribution {
                form: Form::Lane16,
                shape: &shape,
                arena: &flat,
                weights: &expert,
                hidden: &hidden,
                routing: 1.0,
                rounding: crate::model_spec::SwigluRounding::Once,
                limit: 0.0,
                routed_weight: crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
            },
            &mut output,
            &mut scratch,
        )?;
        assert!(output.iter().all(|v| v.to_bits() == expected.to_bits()));
        println!(
            "expert_silu_boundary_once arm={} bit_mismatches=0",
            isa.name()
        );
    }
    let arena = HostBlocks::new(1, flat.len())?;
    arena.claim(0)?.slice()?.copy_from_slice(&flat);
    let once_experts = [expert.clone()];
    let pool = ExpertPool::new_with_swiglu_rounding(
        2,
        shape,
        1,
        1,
        None,
        crate::model_spec::SwigluRounding::Once,
    )?;
    pool.run(Job {
        form: Form::Lane16,
        arena,
        hidden: &hidden,
        rows: 1,
        experts: &once_experts,
        assignments: &assignments,
        out: &mut output,
    })?;
    assert!(output.iter().all(|v| v.to_bits() == expected.to_bits()));
    println!("expert_silu_boundary_once arm=pool bit_mismatches=0");
    for isa in [Isa::Scalar, Isa::Avx2, Isa::Avx512Bf16, Isa::Neon] {
        if !isa.available() {
            continue;
        }
        fp8_contribution(
            isa,
            Fp8Contribution {
                form: Form::Lane16,
                shape: &shape,
                slot: &native,
                slot_layout: &slot,
                hidden: &hidden,
                routing: 1.0,
                rounding: crate::model_spec::SwigluRounding::Once,
                limit: 0.0,
                routed_weight: crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
            },
            &mut output,
            &mut scratch,
        )?;
        assert!(output.iter().all(|v| v.to_bits() == expected.to_bits()));
        println!(
            "expert_silu_boundary_once arm=fp8_{} bit_mismatches=0",
            isa.name()
        );
    }
    flat[h] = bf16::from_f32(-3.0);
    flat[(i + 1) * h] = bf16::from_f32(0.7);
    for row in 0..h {
        flat[2 * i * h + row * i + 1] = bf16::ONE;
    }
    let routing = bf16::from_f32(0.1).to_f32();
    let mut after = vec![bf16::ZERO; h];
    let mut before = vec![bf16::ZERO; h];
    contribution(
        Isa::Scalar,
        Contribution {
            form: Form::Lane16,
            shape: &shape,
            arena: &flat,
            weights: &expert,
            hidden: &hidden,
            routing,
            rounding: crate::model_spec::SwigluRounding::Twice,
            limit: 0.0,
            routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
        },
        &mut after,
        &mut scratch,
    )?;
    contribution(
        Isa::Scalar,
        Contribution {
            form: Form::Lane16,
            shape: &shape,
            arena: &flat,
            weights: &expert,
            hidden: &hidden,
            routing,
            rounding: crate::model_spec::SwigluRounding::Twice,
            limit: 0.0,
            routed_weight: crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
        },
        &mut before,
        &mut scratch,
    )?;
    assert_ne!(after, before);
    println!("expert_routed_weight_boundary bit_mismatches>0");
    let gate = bf16::from_bits(0x3f49);
    let up = bf16::from_bits(0x3e5f);
    let denominator = 1.0 + (-gate.to_f32()).exp();
    let division = bf16::from_f32((gate.to_f32() / denominator) * up.to_f32());
    let reciprocal = bf16::from_f32((gate.to_f32() * (1.0 / denominator)) * up.to_f32());
    assert_eq!(division.to_bits(), 0x3df1);
    assert_ne!(division.to_bits(), reciprocal.to_bits());
    for form in [Form::Lane8, Form::Lane16] {
        let actual = silu_mul(gate, up, crate::model_spec::SwigluRounding::Once, 0.0, form)?;
        assert_eq!(actual.to_bits(), division.to_bits());
        println!("expert_silu_once_form form={form:?} bit_mismatches=0 reciprocal_control=true");
    }
    Ok(())
}

#[test]
fn scalar_matches_the_fp64_reference_at_the_bf16_boundaries() -> Result<()> {
    let shape = production_shape();
    let arena = build_arena(&shape, 4);
    let mut scratch = Scratch::new(&shape);
    let mut elements = 0usize;
    let mut differing = 0usize;
    let mut worst = 0u32;
    for (expert, routing) in [(0usize, 0.3125f32), (1, -0.5), (2, 0.0625), (3, 1.0)] {
        let hidden = hidden_row(&shape, expert);
        let routing = bf16::from_f32(routing).to_f32();
        let mut out = vec![bf16::ZERO; shape.hidden];
        contribution(
            Isa::Scalar,
            Contribution {
                form: Form::Lane16,
                shape: &shape,
                arena: &arena_flat(&arena),
                weights: &weights(&shape, expert),
                hidden: &hidden,
                routing,
                rounding: crate::model_spec::SwigluRounding::Twice,
                limit: 0.0,
                routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
            },
            &mut out,
            &mut scratch,
        )?;
        let expected = reference(
            &shape,
            &arena_flat(&arena),
            &weights(&shape, expert),
            &hidden,
            routing,
        );
        for (actual, expected) in out.iter().zip(&expected) {
            let distance = order_key(*actual).abs_diff(order_key(*expected));
            elements += 1;
            differing += usize::from(distance != 0);
            worst = worst.max(distance);
        }
    }
    println!(
        "{}",
        serde_json::json!({
            "scalar_vs_fp64": {
                "elements": elements,
                "differing": differing,
                "max_bf16_steps": worst,
            }
        })
    );
    assert_eq!(worst, 0, "FP32 and FP64 rounded contributions differ");
    Ok(())
}

fn fp8_fixture(shape: &Shape) -> (Vec<u8>, crate::experts::catalogue::Fp8Slot) {
    let geometry = crate::experts::catalogue::ExpertGeometry {
        first_layer: 0,
        layers: 1,
        experts: 1,
        hidden: shape.hidden as u32,
        intermediate: shape.intermediate as u32,
        top_k: 1,
    };
    let layout = crate::experts::catalogue::ExpertLayout::new(
        crate::model_spec::ExpertFormat::Fp8W8a16,
        &geometry,
    )
    .unwrap();
    let crate::experts::catalogue::ExpertLayout::Fp8W8a16(slot_layout) = layout else {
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

#[test]
fn fp8_effective_weight_rounds_to_bf16_before_the_dot() -> Result<()> {
    let scale = bf16::from_f32(1.0078125);
    let product = crate::fp8::decode_e4m3(0x3f) * scale.to_f32();
    let rounded = f32::from(crate::fp8::effective_weight(0x3f, scale));
    assert_eq!(product, 1.889_648_4);
    assert_eq!(rounded, 1.890_625);
    assert_ne!(product, rounded);
    let x = [1.0f32];
    let codes = [0x3f];
    for isa in [Isa::Scalar, Isa::Avx2, Isa::Avx512Bf16, Isa::Neon] {
        if !isa.available() {
            println!("arm {} unavailable", isa.name());
            continue;
        }
        // SAFETY: the arm was selected by `Isa::detect` or checked by `Isa::available`.
        let value = unsafe { (arm_for(isa)?.dot_e4m3)(&x, &codes, scale, Form::Lane16) };
        assert_eq!(value, rounded, "{} feeds the unrounded weight", isa.name());
    }
    Ok(())
}

/// FP64 accumulation over the dequantized weights with the model's BF16 rounding points.
fn fp8_oracle(
    shape: &Shape,
    slot: &[u8],
    layout: &crate::experts::catalogue::Fp8Slot,
    hidden: &[bf16],
    routing: f32,
) -> Vec<bf16> {
    let (h, i) = (shape.hidden, shape.intermediate);
    let scale = |range: &std::ops::Range<u64>, row: usize| -> bf16 {
        let at = range.start as usize + 2 * row;
        bf16::from_bits(u16::from_le_bytes([slot[at], slot[at + 1]]))
    };
    let mut gate_w = vec![0.0f32; i * h];
    let mut up_w = vec![0.0f32; i * h];
    for j in 0..i {
        let gate_scale = scale(&layout.gate_scale, j);
        let up_scale = scale(&layout.up_scale, j);
        for k in 0..h {
            gate_w[j * h + k] = f32::from(crate::fp8::effective_weight(
                slot[layout.gate.start as usize + j * h + k],
                gate_scale,
            ));
            up_w[j * h + k] = f32::from(crate::fp8::effective_weight(
                slot[layout.up.start as usize + j * h + k],
                up_scale,
            ));
        }
    }
    let mut down_w = vec![0.0f32; h * i];
    for k in 0..h {
        let down_scale = scale(&layout.down_scale, k);
        for j in 0..i {
            down_w[k * i + j] = f32::from(crate::fp8::effective_weight(
                slot[layout.down.start as usize + k * i + j],
                down_scale,
            ));
        }
    }
    let mut gate = vec![0.0f64; i];
    let mut up = vec![0.0f64; i];
    for j in 0..i {
        for k in 0..h {
            gate[j] += f64::from(hidden[k]) * f64::from(gate_w[j * h + k]);
            up[j] += f64::from(hidden[k]) * f64::from(up_w[j * h + k]);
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
    let mut out = Vec::with_capacity(h);
    for k in 0..h {
        let mut acc = 0.0f64;
        for j in 0..i {
            acc += activated[j] * f64::from(down_w[k * i + j]);
        }
        let linear = bf16::from_f32(acc as f32);
        out.push(bf16::from_f32(f32::from(linear) * routing));
    }
    out
}

#[test]
fn fp8_scalar_matches_the_oracle_at_the_bf16_boundaries() -> Result<()> {
    let shape = production_shape();
    let (slot, layout) = fp8_fixture(&shape);
    let mut scratch = Scratch::new(&shape);
    let mut elements = 0usize;
    let mut differing = 0usize;
    let mut worst = 0u32;
    for (row, routing) in [(0usize, 0.3125f32), (1, -0.5), (2, 0.0625), (3, 1.0)] {
        let hidden = hidden_row(&shape, row);
        let routing = bf16::from_f32(routing).to_f32();
        let mut out = vec![bf16::ZERO; shape.hidden];
        fp8_contribution(
            Isa::Scalar,
            Fp8Contribution {
                form: Form::Lane16,
                shape: &shape,
                slot: &slot,
                slot_layout: &layout,
                hidden: &hidden,
                routing,
                rounding: crate::model_spec::SwigluRounding::Twice,
                limit: 0.0,
                routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
            },
            &mut out,
            &mut scratch,
        )?;
        let expected = fp8_oracle(&shape, &slot, &layout, &hidden, routing);
        for (actual, expected) in out.iter().zip(&expected) {
            let distance = order_key(*actual).abs_diff(order_key(*expected));
            elements += 1;
            differing += usize::from(distance != 0);
            worst = worst.max(distance);
        }
    }
    println!(
        "{}",
        serde_json::json!({
            "fp8_scalar_vs_oracle": {
                "elements": elements,
                "differing": differing,
                "max_bf16_steps": worst,
            }
        })
    );
    assert_eq!(worst, 0, "FP32 and FP64 rounded contributions differ");
    Ok(())
}

#[test]
fn fp8_pool_matches_native_contributions_and_holds_block_leases() -> Result<()> {
    let shape = production_shape();
    let (codes, slot) = fp8_fixture(&shape);
    let layout = ExpertLayout::Fp8W8a16(slot.clone());
    let per = codes.len() / 2;
    let arena = HostBlocks::new(4, per)?;
    for block in [1, 3] {
        let mut claim = arena.claim(block)?;
        for (dst, bytes) in claim.slice()?.iter_mut().zip(codes.as_chunks::<2>().0) {
            *dst = bf16::from_le_bytes(*bytes);
        }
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
        fp8_contribution(
            Isa::Scalar,
            Fp8Contribution {
                form: Form::Lane16,
                shape: &shape,
                slot: &codes,
                slot_layout: &slot,
                hidden: &hidden[item.row as usize * shape.hidden..][..shape.hidden],
                routing: item.weight,

                rounding: crate::model_spec::SwigluRounding::Twice,
                limit: 0.0,
                routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
            },
            &mut expected[item.choice as usize * shape.hidden..][..shape.hidden],
            &mut scratch,
        )?;
    }
    let bits = |values: &[bf16]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for workers in [1, 4] {
        let pool = ExpertPool::new(workers, shape, 2, 6, Some(slot.clone()))?;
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
        println!(
            "PASS FP8_POOL stored_gate=[512,2048] stored_down=[2048,512] rows=2 choices=3 slots=6 workers={workers} isa={} bit_mismatches=0 leases=true bounds=true",
            pool.isa().name()
        );
    }
    {
        let mut claim = arena.claim(3)?;
        let bytes = claim.slice()?;
        bytes[slot.down_scale.start as usize / 2..slot.down_scale.end as usize / 2].rotate_left(1);
    }
    let pool = ExpertPool::new(4, shape, 2, 6, Some(slot))?;
    let mut wrong = vec![bf16::ZERO; expected.len()];
    pool.run(Job {
        form: Form::Lane16,
        arena,
        hidden: &hidden,
        rows: 2,
        experts: &experts,
        assignments: &assignments,
        out: &mut wrong,
    })?;
    let mismatches = bits(&wrong)
        .iter()
        .zip(bits(&expected))
        .filter(|(a, b)| **a != *b)
        .count();
    assert!(mismatches > 0);
    println!("PASS FP8_POOL_SCALE_ROW_CONTROL bit_mismatches={mismatches}");
    Ok(())
}

#[test]
fn fp8_detected_arms_match_the_scalar_arm_bitwise() -> Result<()> {
    let shape = production_shape();
    let (slot, layout) = fp8_fixture(&shape);
    let mut scratch = Scratch::new(&shape);
    for (row, routing) in [(0usize, 0.3125f32), (1, -0.5)] {
        let hidden = hidden_row(&shape, row);
        let routing = bf16::from_f32(routing).to_f32();
        let mut scalar = vec![bf16::ZERO; shape.hidden];
        fp8_contribution(
            Isa::Scalar,
            Fp8Contribution {
                form: Form::Lane16,
                shape: &shape,
                slot: &slot,
                slot_layout: &layout,
                hidden: &hidden,
                routing,
                rounding: crate::model_spec::SwigluRounding::Twice,
                limit: 0.0,
                routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
            },
            &mut scalar,
            &mut scratch,
        )?;
        for isa in [Isa::Avx2, Isa::Avx512Bf16, Isa::Neon] {
            if !isa.available() {
                println!("arm {} unavailable", isa.name());
                continue;
            }
            let mut out = vec![bf16::ZERO; shape.hidden];
            fp8_contribution(
                isa,
                Fp8Contribution {
                    form: Form::Lane16,
                    shape: &shape,
                    slot: &slot,
                    slot_layout: &layout,
                    hidden: &hidden,
                    routing,
                    rounding: crate::model_spec::SwigluRounding::Twice,
                    limit: 0.0,
                    routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
                },
                &mut out,
                &mut scratch,
            )?;
            assert_eq!(out, scalar, "{} differs from the scalar arm", isa.name());
            println!("fp8 arm {} bitwise", isa.name());
        }
        let mut mutated = slot.clone();
        let down_scale = layout.down_scale.start as usize;
        mutated[down_scale + 1] ^= 0x80;
        let mut mutant = vec![bf16::ZERO; shape.hidden];
        fp8_contribution(
            Isa::Scalar,
            Fp8Contribution {
                form: Form::Lane16,
                shape: &shape,
                slot: &mutated,
                slot_layout: &layout,
                hidden: &hidden,
                routing,
                rounding: crate::model_spec::SwigluRounding::Twice,
                limit: 0.0,
                routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
            },
            &mut mutant,
            &mut scratch,
        )?;
        assert_ne!(
            mutant, scalar,
            "a flipped down-scale sign left the output unchanged"
        );
    }
    Ok(())
}

#[test]
fn detected_arms_match_the_scalar_arm_bitwise() -> Result<()> {
    let shape = production_shape();
    let arena = build_arena(&shape, 4);
    let mut scratch = Scratch::new(&shape);
    for (expert, routing) in [(0usize, 0.3125f32), (1, -0.5), (2, 0.0625), (3, 1.0)] {
        let hidden = hidden_row(&shape, expert);
        let weights0 = weights(&shape, expert);
        let routing = bf16::from_f32(routing).to_f32();
        let mut scalar = vec![bf16::ZERO; shape.hidden];
        contribution(
            Isa::Scalar,
            Contribution {
                form: Form::Lane16,
                shape: &shape,
                arena: &arena_flat(&arena),
                weights: &weights0,
                hidden: &hidden,
                routing,
                rounding: crate::model_spec::SwigluRounding::Twice,
                limit: 0.0,
                routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
            },
            &mut scalar,
            &mut scratch,
        )?;
        for isa in [Isa::Avx2, Isa::Avx512Bf16, Isa::Neon] {
            if !isa.available() {
                println!("arm {} unavailable", isa.name());
                continue;
            }
            let mut out = vec![bf16::ZERO; shape.hidden];
            contribution(
                isa,
                Contribution {
                    form: Form::Lane16,
                    shape: &shape,
                    arena: &arena_flat(&arena),
                    weights: &weights0,
                    hidden: &hidden,
                    routing,
                    rounding: crate::model_spec::SwigluRounding::Twice,
                    limit: 0.0,
                    routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
                },
                &mut out,
                &mut scratch,
            )?;
            assert!(
                out.iter()
                    .zip(&scalar)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{} differs from the scalar arm",
                isa.name()
            );
        }
    }
    Ok(())
}

#[test]
fn gate_up_split_and_expert_pointer_controls_change_the_result() -> Result<()> {
    let shape = production_shape();
    let arena = build_arena(&shape, 2);
    let hidden = hidden_row(&shape, 0);
    let routing = bf16::from_f32(0.25).to_f32();
    let mut scratch = Scratch::new(&shape);
    let mut correct = vec![bf16::ZERO; shape.hidden];
    contribution(
        Isa::Scalar,
        Contribution {
            form: Form::Lane16,
            shape: &shape,
            arena: &arena_flat(&arena),
            weights: &weights(&shape, 0),
            hidden: &hidden,
            routing,
            rounding: crate::model_spec::SwigluRounding::Twice,
            limit: 0.0,
            routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
        },
        &mut correct,
        &mut scratch,
    )?;
    let mut wrong_expert = vec![bf16::ZERO; shape.hidden];
    contribution(
        Isa::Scalar,
        Contribution {
            form: Form::Lane16,
            shape: &shape,
            arena: &arena_flat(&arena),
            weights: &weights(&shape, 1),
            hidden: &hidden,
            routing,
            rounding: crate::model_spec::SwigluRounding::Twice,
            limit: 0.0,
            routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
        },
        &mut wrong_expert,
        &mut scratch,
    )?;
    assert!(
        correct != wrong_expert,
        "wrong expert pointer produced identical output"
    );
    let (h, i) = (shape.hidden, shape.intermediate);
    let flat = arena_flat(&arena);
    let mut shifted: Vec<bf16> = flat.clone();
    let source = &flat[..2 * i * h];
    for j in 0..i - 1 {
        shifted[(i + j) * h..][..h].copy_from_slice(&source[(i + j + 1) * h..][..h]);
    }
    shifted[(2 * i - 1) * h..][..h].copy_from_slice(&source[i * h..][..h]);
    let shifted_weights = ExpertWeights {
        gate_up: 0..2 * i * h,
        gate_up_stride: h,
        down: 2 * i * h..per_expert(&shape),
        down_stride: i,
    };
    let mut split = vec![bf16::ZERO; shape.hidden];
    contribution(
        Isa::Scalar,
        Contribution {
            form: Form::Lane16,
            shape: &shape,
            arena: &shifted,
            weights: &shifted_weights,
            hidden: &hidden,
            routing,
            rounding: crate::model_spec::SwigluRounding::Twice,
            limit: 0.0,
            routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
        },
        &mut split,
        &mut scratch,
    )?;
    assert!(
        correct != split,
        "gate/up split shifted by one row produced identical output"
    );
    Ok(())
}

#[test]
fn pool_matches_single_threaded_contributions() -> Result<()> {
    for shape in [Shape::new(128, 64)?, Shape::new(64, 128)?] {
        let arena = build_arena(&shape, 8);
        let mut scratch = Scratch::new(&shape);
        let rows = 8usize;
        let hidden: Vec<bf16> = (0..rows * shape.hidden).map(|k| pattern(k, 0.7)).collect();
        for experts_used in 1usize..=8 {
            let mut assignments = Vec::new();
            for row in 0..rows {
                for choice in 0..8 {
                    assignments.push(Assignment {
                        row: row as u32,
                        choice: (row * 8 + choice) as u32,
                        expert: ((row * 3 + choice) % experts_used) as u32,
                        weight: bf16::from_f32(0.125 * (choice as f32 + 1.0)).to_f32(),
                    });
                }
            }
            let experts: Vec<_> = (0..experts_used).map(|e| weights(&shape, e)).collect();
            let mut expected = vec![bf16::ZERO; assignments.len() * shape.hidden];
            for assignment in &assignments {
                let row = &hidden[assignment.row as usize * shape.hidden..][..shape.hidden];
                let out =
                    &mut expected[assignment.choice as usize * shape.hidden..][..shape.hidden];
                contribution(
                    Isa::Scalar,
                    Contribution {
                        form: Form::Lane16,
                        shape: &shape,
                        arena: &arena_flat(&arena),
                        weights: &experts[assignment.expert as usize],
                        hidden: row,
                        routing: assignment.weight,

                        rounding: crate::model_spec::SwigluRounding::Twice,
                        limit: 0.0,
                        routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
                    },
                    out,
                    &mut scratch,
                )?;
            }
            for workers in [1usize, 2, 4, 8, 24] {
                let pool = ExpertPool::new(workers, shape, rows, assignments.len(), None)?;
                let mut out = vec![bf16::ZERO; assignments.len() * shape.hidden];
                pool.run(Job {
                    form: Form::Lane16,
                    arena: arena.clone(),
                    hidden: &hidden,
                    rows,
                    experts: &experts,
                    assignments: &assignments,
                    out: &mut out,
                })?;
                assert_eq!(out, expected, "workers {workers}, experts {experts_used}");
                // Assignment order must not move results: `out` is indexed by choice slot.
                let mut shuffled = assignments.clone();
                shuffled.reverse();
                let mut out = vec![bf16::ZERO; assignments.len() * shape.hidden];
                pool.run(Job {
                    form: Form::Lane16,
                    arena: arena.clone(),
                    hidden: &hidden,
                    rows,
                    experts: &experts,
                    assignments: &shuffled,
                    out: &mut out,
                })?;
                assert_eq!(
                    out, expected,
                    "reversed assignment order, workers {workers}, experts {experts_used}"
                );
            }
        }
    }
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
        let out = &mut expected[assignment.choice as usize * shape.hidden..][..shape.hidden];
        contribution(
            Isa::Scalar,
            Contribution {
                form: Form::Lane16,
                shape,
                arena: &flat,
                weights: &fixture.experts[assignment.expert as usize],
                hidden: row,
                routing: assignment.weight,

                rounding: crate::model_spec::SwigluRounding::Twice,
                limit: 0.0,
                routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
            },
            out,
            &mut scratch,
        )?;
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
    let mut normal = vec![bf16::ZERO; expected.len()];
    pool.run(fixture_job(&fixture, &mut normal))?;
    assert_eq!(normal, expected);

    pool.prewake()?;
    assert!(
        pool.shared
            .prewake
            .load(std::sync::atomic::Ordering::Acquire)
    );
    let mut prewoken = vec![bf16::ZERO; expected.len()];
    let pending = pool.submit(fixture_job(&fixture, &mut prewoken))?;
    assert!(
        !pool
            .shared
            .prewake
            .load(std::sync::atomic::Ordering::Acquire)
    );
    pool.finish(pending)?;
    assert_eq!(prewoken, expected);

    pool.prewake()?;
    pool.stop_prewake()?;
    assert!(
        !pool
            .shared
            .prewake
            .load(std::sync::atomic::Ordering::Acquire)
    );
    let mut stopped = vec![bf16::ZERO; expected.len()];
    pool.run(fixture_job(&fixture, &mut stopped))?;
    assert_eq!(stopped, expected);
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
    let mut cells = Vec::new();
    for rows in [1u32, 2] {
        for (workers, groups, seconds) in [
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
        ] {
            cells.push(crate::experts::plan::ServiceCell {
                workers,
                rows,
                experts: groups,
                seconds,
            });
        }
    }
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
    for groups in [1, 4, 2, 3, 4, 1].into_iter().cycle().take(48) {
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
fn pending_guard_holds_the_lease_until_finish() -> Result<()> {
    let fixture = pool_fixture()?;
    let pool = ExpertPool::new(2, fixture.shape, 2, fixture.assignments.len(), None)?;
    let mut out = vec![bf16::ZERO; fixture.assignments.len() * fixture.shape.hidden];
    let block = u32::try_from(fixture.experts[0].gate_up.start / fixture.arena.block_elements())?;
    let pending = pool.submit(fixture_job(&fixture, &mut out))?;
    assert!(
        fixture.arena.claim(block).is_err(),
        "a pending guard must keep its lease"
    );
    pool.finish(pending)?;
    assert!(
        fixture.arena.claim(block).is_ok(),
        "finish must release the lease"
    );
    Ok(())
}

#[test]
fn overlapping_submit_errors_without_touching_its_output() -> Result<()> {
    let fixture = pool_fixture()?;
    let pool = ExpertPool::new(2, fixture.shape, 2, fixture.assignments.len(), None)?;
    let mut first = vec![bf16::ZERO; fixture.assignments.len() * fixture.shape.hidden];
    let pending = pool.submit(fixture_job(&fixture, &mut first))?;
    let mut second = vec![bf16::from_f32(-3.0); fixture.assignments.len() * fixture.shape.hidden];
    let error = pool
        .submit(fixture_job(&fixture, &mut second))
        .err()
        .context("overlapping submit must fail")?
        .to_string();
    assert!(error.contains("already pending"), "{error}");
    assert!(
        second.iter().all(|value| *value == bf16::from_f32(-3.0)),
        "an errored submit must leave its output unmodified"
    );
    pool.finish(pending)?;
    Ok(())
}

#[test]
fn dropping_the_guard_waits_and_releases() -> Result<()> {
    let fixture = pool_fixture()?;
    let expected = expected_output(&fixture)?;
    let pool = ExpertPool::new(2, fixture.shape, 2, fixture.assignments.len(), None)?;
    let mut out = vec![bf16::ZERO; fixture.assignments.len() * fixture.shape.hidden];
    {
        let _pending = pool.submit(fixture_job(&fixture, &mut out))?;
    }
    assert_eq!(out, expected, "drop must wait for completion");
    let block = u32::try_from(fixture.experts[0].gate_up.start / fixture.arena.block_elements())?;
    assert!(
        fixture.arena.claim(block).is_ok(),
        "drop must release the lease"
    );
    Ok(())
}

#[test]
fn run_and_submit_finish_are_bitwise_identical() -> Result<()> {
    let fixture = pool_fixture()?;
    let expected = expected_output(&fixture)?;
    let pool = ExpertPool::new(2, fixture.shape, 2, fixture.assignments.len(), None)?;
    let mut out_run = vec![bf16::ZERO; fixture.assignments.len() * fixture.shape.hidden];
    pool.run(fixture_job(&fixture, &mut out_run))?;
    let mut out_seam = vec![bf16::ZERO; fixture.assignments.len() * fixture.shape.hidden];
    let pending = pool.submit(fixture_job(&fixture, &mut out_seam))?;
    pool.finish(pending)?;
    let bits = |values: &[bf16]| {
        values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        bits(&out_run),
        bits(&out_seam),
        "run and submit+finish differ"
    );
    assert_eq!(out_run, expected);
    Ok(())
}

#[test]
fn pool_production_shape_matches_scalar() -> Result<()> {
    let shape = production_shape();
    let arena = build_arena(&shape, 4);
    let hidden = hidden_row(&shape, 0);
    let experts: Vec<_> = (0..4).map(|e| weights(&shape, e)).collect();
    let assignments: Vec<_> = (0..8)
        .map(|choice| Assignment {
            row: 0,
            choice,
            expert: choice % 4,
            weight: bf16::from_f32(0.125).to_f32(),
        })
        .collect();
    let pool = ExpertPool::new(4, shape, 1, assignments.len(), None)?;
    let mut scratch = Scratch::new(&shape);
    for form in [Form::Lane8, Form::Lane16, Form::Lane8] {
        let mut expected = vec![bf16::ZERO; assignments.len() * shape.hidden];
        for assignment in &assignments {
            let out = &mut expected[assignment.choice as usize * shape.hidden..][..shape.hidden];
            contribution(
                Isa::Scalar,
                Contribution {
                    form,
                    shape: &shape,
                    arena: &arena_flat(&arena),
                    weights: &experts[assignment.expert as usize],
                    hidden: &hidden,
                    routing: assignment.weight,

                    rounding: crate::model_spec::SwigluRounding::Twice,
                    limit: 0.0,
                    routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
                },
                out,
                &mut scratch,
            )?;
        }
        let mut out = vec![bf16::ZERO; assignments.len() * shape.hidden];
        pool.run(Job {
            form,
            arena: arena.clone(),
            hidden: &hidden,
            rows: 1,
            experts: &experts,
            assignments: &assignments,
            out: &mut out,
        })?;
        assert_eq!(out, expected, "per-job form {form:?}");
    }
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
    let mut out = vec![bf16::ZERO; shape.hidden];
    pool.run(Job {
        form: Form::Lane16,
        arena: arena.clone(),
        hidden: &hidden,
        rows: 1,
        experts: &experts,
        assignments: &[good],
        out: &mut out,
    })?;
    assert!(ExpertPool::new(0, shape, 1, 1, None).is_err());
    assert!(
        pool.run(Job {
            form: Form::Lane16,
            arena: arena.clone(),
            hidden: &hidden,
            rows: 2,
            experts: &experts,
            assignments: &[good],
            out: &mut out,
        })
        .is_err()
    );
    assert!(
        pool.run(Job {
            form: Form::Lane16,
            arena: arena.clone(),
            hidden: &hidden[..shape.hidden - 1],
            rows: 1,
            experts: &experts,
            assignments: &[good],
            out: &mut out,
        })
        .is_err()
    );
    let bad_row = Assignment { row: 1, ..good };
    assert!(
        pool.run(Job {
            form: Form::Lane16,
            arena: arena.clone(),
            hidden: &hidden,
            rows: 1,
            experts: &experts,
            assignments: &[bad_row],
            out: &mut out,
        })
        .is_err()
    );
    let bad_expert = Assignment { expert: 1, ..good };
    assert!(
        pool.run(Job {
            form: Form::Lane16,
            arena: arena.clone(),
            hidden: &hidden,
            rows: 1,
            experts: &experts,
            assignments: &[bad_expert],
            out: &mut out,
        })
        .is_err()
    );
    let duplicate = Assignment { choice: 0, ..good };
    assert!(
        pool.run(Job {
            form: Form::Lane16,
            arena: arena.clone(),
            hidden: &hidden,
            rows: 1,
            experts: &experts,
            assignments: &[good, duplicate],
            out: &mut out,
        })
        .is_err()
    );
    let bad_choice = Assignment { choice: 1, ..good };
    assert!(
        pool.run(Job {
            form: Form::Lane16,
            arena,
            hidden: &hidden,
            rows: 1,
            experts: &experts,
            assignments: &[good, bad_choice],
            out: &mut out,
        })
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
    let read = |name: &str| -> Result<Vec<bf16>> {
        let tensor = tensors.tensor(name)?;
        ensure!(
            tensor.dtype() == safetensors::Dtype::BF16,
            "{name} must be BF16"
        );
        Ok(tensor
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|v| bf16::from_bits(u16::from_le_bytes(*v)))
            .collect())
    };
    let shape = production_shape();
    let hidden = read("x")?;
    let gate_up = read("gate_up")?;
    let down = read("down")?;
    let weight = read("weight")?;
    let expected = read("contribution")?;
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
    let arena: Arc<[bf16]> = Arc::from(values.into_boxed_slice());
    let weights = ExpertWeights {
        gate_up: 0..2 * shape.intermediate * shape.hidden,
        gate_up_stride: shape.hidden,
        down: 2 * shape.intermediate * shape.hidden..per_expert(&shape),
        down_stride: shape.intermediate,
    };
    let reference64 = reference(&shape, &arena, &weights, &hidden, weight[0].to_f32());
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
        let mut out = vec![bf16::ZERO; shape.hidden];
        contribution(
            isa,
            Contribution {
                form: Form::Lane16,
                shape: &shape,
                arena: &arena,
                weights: &weights,
                hidden: &hidden,
                routing: weight[0].to_f32(),

                rounding: crate::model_spec::SwigluRounding::Twice,
                limit: 0.0,
                routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
            },
            &mut out,
            &mut scratch,
        )?;
        let mut different = 0usize;
        let mut worst = 0u32;
        for (actual, reference) in out.iter().zip(&expected) {
            let distance = order_key(*actual).abs_diff(order_key(*reference));
            different += usize::from(distance != 0);
            worst = worst.max(distance);
        }
        println!(
            "{}",
            serde_json::json!({
                "torch_parity": {
                    "isa": isa.name(),
                    "elements": out.len(),
                    "different": different,
                    "max_bf16_steps": worst,
                }
            })
        );
        assert!(
            worst <= reference_noise,
            "{} differs from the torch contribution beyond the reference noise",
            isa.name()
        );
    }
    Ok(())
}

/// 12.5x the 64 MiB LLC of the Ryzen 7950X; 128 x 6,291,456 B = 805 MB.
const RING_EXPERTS: usize = 128;

#[test]
#[ignore = "descriptive CPU timing table"]
fn service_time_table() -> Result<()> {
    let shape = production_shape();
    let per = per_expert(&shape);
    println!(
        "{}",
        serde_json::json!({
            "table": "service_time",
            "isa": Isa::detect().name(),
            "ring_experts": RING_EXPERTS,
            "ring_bytes": RING_EXPERTS * per * 2,
            "expert_bytes": per * 2,
        })
    );
    let cells = measure_service_table(
        shape,
        RING_EXPERTS as u32,
        &[1, 2, 4, 8, 16, 24],
        &[1, 2, 5, 8],
        &[1, 2, 4, 8],
        crate::model_spec::ExpertFormat::Bf16,
        Form::Lane16,
    )?;
    for cell in cells {
        let cold_bytes = f64::from(cell.experts) * per as f64 * 2.0;
        let flops = f64::from(cell.rows * cell.experts)
            * 6.0
            * shape.hidden as f64
            * shape.intermediate as f64;
        println!(
            "{}",
            serde_json::json!({
                "workers": cell.workers,
                "rows": cell.rows,
                "missed": cell.experts,
                "seconds": cell.seconds,
                "GFLOPs": flops / cell.seconds / 1e9,
                "cold_GB_s": cold_bytes / cell.seconds / 1e9,
            })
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
                let (v0, v1) = x86::decode16_vpshufb(chunk.as_ptr());
                std::arch::x86_64::_mm256_storeu_ps(lo.as_mut_ptr(), v0);
                std::arch::x86_64::_mm256_storeu_ps(hi.as_mut_ptr(), v1);
            }
            for i in 0..8 {
                let expected_lo = crate::fp8::decode_e4m3(chunk[i]);
                let expected_hi = crate::fp8::decode_e4m3(chunk[8 + i]);
                if expected_lo.is_nan() {
                    assert!(lo[i].is_nan(), "code={:#04x}", chunk[i]);
                } else {
                    assert_eq!(
                        lo[i].to_bits(),
                        expected_lo.to_bits(),
                        "code={:#04x}",
                        chunk[i]
                    );
                }
                if expected_hi.is_nan() {
                    assert!(hi[i].is_nan(), "code={:#04x}", chunk[8 + i]);
                } else {
                    assert_eq!(
                        hi[i].to_bits(),
                        expected_hi.to_bits(),
                        "code={:#04x}",
                        chunk[8 + i]
                    );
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
                let regs = aarch64::decode16_neon(chunk.as_ptr());
                for (i, reg) in regs.into_iter().enumerate() {
                    std::arch::aarch64::vst1q_f32(decoded.as_mut_ptr().add(i * 4), reg);
                }
            }
            for i in 0..16 {
                let expected = crate::fp8::decode_e4m3(chunk[i]);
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

    for shape in [production_shape(), Shape::new(40, 24)?] {
        let bf16_arena = build_arena(&shape, 4);
        let bf16_flat = arena_flat(&bf16_arena);
        let bf16_experts: Vec<_> = (0..4).map(|e| weights(&shape, e)).collect();

        let (fp8_codes, fp8_slot) = fp8_fixture(&shape);
        let fp8_layout = ExpertLayout::Fp8W8a16(fp8_slot.clone());
        let fp8_per = fp8_codes.len() / 2;
        let fp8_arena = HostBlocks::new(4, fp8_per)?;
        let mut fp8_slots_bytes = Vec::with_capacity(4);
        for block in 0..4u32 {
            let mut mutated = fp8_codes.clone();
            for (idx, b) in mutated[..3 * shape.hidden * shape.intermediate]
                .iter_mut()
                .enumerate()
            {
                *b = (((idx * 37 + 11 + block as usize * 13) % 64) as u8)
                    | ((((idx / 7 + block as usize) & 1) as u8) << 7);
            }
            let mut claim = fp8_arena.claim(block)?;
            for (dst, bytes) in claim.slice()?.iter_mut().zip(mutated.as_chunks::<2>().0) {
                *dst = bf16::from_le_bytes(*bytes);
            }
            fp8_slots_bytes.push(mutated);
        }
        let fp8_experts = (0..4u32)
            .map(|block| {
                ExpertWeights::from_slot(shape, fp8_arena.block_range(block)?, &fp8_layout)
            })
            .collect::<Result<Vec<_>>>()?;

        let max_rows = 10usize;
        let hidden: Vec<bf16> = (0..max_rows)
            .flat_map(|row| hidden_row(&shape, row))
            .collect();
        let mut scratch = Scratch::new(&shape);

        for rows in [1usize, 2, 3, 5, 8, 10] {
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
                contribution(
                    Isa::Scalar,
                    Contribution {
                        form: Form::Lane16,
                        shape: &shape,
                        arena: &bf16_flat,
                        weights: &bf16_experts[item.expert as usize],
                        hidden: row_slice,
                        routing: item.weight,
                        rounding: crate::model_spec::SwigluRounding::Twice,
                        limit: 0.0,
                        routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
                    },
                    &mut expected_bf16[item.choice as usize * shape.hidden..][..shape.hidden],
                    &mut scratch,
                )?;
                fp8_contribution(
                    Isa::Scalar,
                    Fp8Contribution {
                        form: Form::Lane16,
                        shape: &shape,
                        slot: &fp8_slots_bytes[item.expert as usize],
                        slot_layout: &fp8_slot,
                        hidden: row_slice,
                        routing: item.weight,
                        rounding: crate::model_spec::SwigluRounding::Twice,
                        limit: 0.0,
                        routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
                    },
                    &mut expected_fp8[item.choice as usize * shape.hidden..][..shape.hidden],
                    &mut scratch,
                )?;
            }

            for workers in [1usize, 4, 24] {
                let bf16_pool = ExpertPool::new(workers, shape, rows, assignments.len(), None)?;
                let mut out_bf16 = vec![bf16::ZERO; expected_bf16.len()];
                bf16_pool.run(Job {
                    form: Form::Lane16,
                    arena: bf16_arena.clone(),
                    hidden: &hidden[..rows * shape.hidden],
                    rows,
                    experts: &bf16_experts,
                    assignments: &assignments,
                    out: &mut out_bf16,
                })?;
                bf16_bit_mismatches += out_bf16
                    .iter()
                    .zip(&expected_bf16)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();

                let fp8_pool = ExpertPool::new(
                    workers,
                    shape,
                    rows,
                    assignments.len(),
                    Some(fp8_slot.clone()),
                )?;
                let mut out_fp8 = vec![bf16::ZERO; expected_fp8.len()];
                fp8_pool.run(Job {
                    form: Form::Lane16,
                    arena: fp8_arena.clone(),
                    hidden: &hidden[..rows * shape.hidden],
                    rows,
                    experts: &fp8_experts,
                    assignments: &assignments,
                    out: &mut out_fp8,
                })?;
                fp8_bit_mismatches += out_fp8
                    .iter()
                    .zip(&expected_fp8)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();

                if shape == production_shape() && rows == 1 && workers == 1 {
                    // Adjacent-lane weight permutation (k ^ 1) run through ExpertPool/Arm.
                    let bf16_mutant_arena = build_arena(&shape, 4);
                    {
                        let mut claim = bf16_mutant_arena.claim(0)?;
                        let slice = claim.slice()?;
                        for pair in slice.as_chunks_mut::<2>().0 {
                            pair.swap(0, 1);
                        }
                    }
                    let mut out_bf16_mutant = vec![bf16::ZERO; expected_bf16.len()];
                    bf16_pool.run(Job {
                        form: Form::Lane16,
                        arena: bf16_mutant_arena,
                        hidden: &hidden[..rows * shape.hidden],
                        rows,
                        experts: &bf16_experts,
                        assignments: &assignments,
                        out: &mut out_bf16_mutant,
                    })?;
                    bf16_mutant_mismatches = out_bf16_mutant
                        .iter()
                        .zip(&expected_bf16)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();

                    let fp8_mutant_arena = HostBlocks::new(4, fp8_per)?;
                    for (block, bytes) in fp8_slots_bytes.iter().enumerate() {
                        let mut mutated = bytes.clone();
                        if block == 0 {
                            for pair in mutated[..3 * shape.hidden * shape.intermediate]
                                .as_chunks_mut::<2>()
                                .0
                            {
                                pair.swap(0, 1);
                            }
                        }
                        let mut claim = fp8_mutant_arena.claim(block as u32)?;
                        for (dst, pair) in claim.slice()?.iter_mut().zip(mutated.as_chunks::<2>().0)
                        {
                            *dst = bf16::from_le_bytes(*pair);
                        }
                    }
                    let mut out_fp8_mutant = vec![bf16::ZERO; expected_fp8.len()];
                    fp8_pool.run(Job {
                        form: Form::Lane16,
                        arena: fp8_mutant_arena,
                        hidden: &hidden[..rows * shape.hidden],
                        rows,
                        experts: &fp8_experts,
                        assignments: &assignments,
                        out: &mut out_fp8_mutant,
                    })?;
                    fp8_mutant_mismatches = out_fp8_mutant
                        .iter()
                        .zip(&expected_fp8)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                }
            }
        }
    }
    assert_eq!(bf16_bit_mismatches, 0, "BF16 multi-row bitwise mismatches");
    assert_eq!(fp8_bit_mismatches, 0, "FP8 multi-row bitwise mismatches");
    assert!(
        bf16_mutant_mismatches > 0 && fp8_mutant_mismatches > 0,
        "lane-permutation mutant control through ExpertPool must fail: bf16={bf16_mutant_mismatches} fp8={fp8_mutant_mismatches}"
    );
    println!(
        "PASS T28_1_MULTI_ROW_GATE stored_gate_up=[1024,2048],[48,40] stored_down=[2048,512],[40,24] rows=1,2,3,5,8,10 R_e=1,2,3,5,8,10 bf16_bit_mismatches={bf16_bit_mismatches} fp8_bit_mismatches={fp8_bit_mismatches} bf16_mutant_mismatches={bf16_mutant_mismatches} fp8_mutant_mismatches={fp8_mutant_mismatches}"
    );
    Ok(())
}

#[test]
fn pool_complete_preserves_unassigned_slots_and_lane8_multirow_and_guards() -> Result<()> {
    // 1. Isa::Avx512Bf16 availability must imply Isa::Avx2 availability.
    if Isa::Avx512Bf16.available() {
        assert!(Isa::Avx2.available());
    }

    // 2. ExpertWeights::validate rejects overflowing strides; fp8_slice rejects inverted range;
    // BeforeDownQuantization is rejected cleanly at entry without panicking.
    let fixture = pool_fixture()?;
    let bad_stride = ExpertWeights {
        gate_up: 0..fixture.arena.elements(),
        gate_up_stride: usize::MAX / 2,
        down: 0..fixture.arena.elements(),
        down_stride: fixture.shape.intermediate,
    };
    assert!(
        bad_stride
            .validate(&fixture.shape, fixture.arena.elements(), None)
            .is_err()
    );
    let inverted = std::ops::Range { start: 32, end: 16 };
    assert!(fp8_slice(&[0u8; 64], &inverted, 16, "inverted").is_err());
    let mut scratch = Scratch::new(&fixture.shape);
    let mut one_out = vec![bf16::ZERO; fixture.shape.hidden];
    let flat = arena_flat(&fixture.arena);
    assert!(
        contribution(
            Isa::Scalar,
            Contribution {
                shape: &fixture.shape,
                arena: &flat,
                weights: &fixture.experts[0],
                hidden: &fixture.hidden[..fixture.shape.hidden],
                routing: 1.0,
                rounding: crate::model_spec::SwigluRounding::Twice,
                limit: 0.0,
                routed_weight: crate::model_spec::RoutedWeightBoundary::BeforeDownQuantization,
                form: Form::Lane16,
            },
            &mut one_out,
            &mut scratch,
        )
        .is_err()
    );
    assert!(
        ExpertPool::new_with_boundaries(
            2,
            fixture.shape,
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

    // 3. Discriminating C2 control: unassigned choice slots in `out` must NOT be overwritten
    // with stale outputs from an earlier job.
    let pool = ExpertPool::new(2, fixture.shape, 2, fixture.assignments.len(), None)?;
    let total_out = fixture.assignments.len() * fixture.shape.hidden;
    let mut out_first = vec![bf16::ZERO; total_out];
    pool.run(fixture_job(&fixture, &mut out_first))?;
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
    // Choice 0 was unassigned in job 2 and must retain sentinel bits; choice 1 must match Scalar Lane8.
    assert!(
        out_second[0..h]
            .iter()
            .all(|v| v.to_bits() == sentinel.to_bits())
    );
    let mut scalar_c1 = vec![bf16::ZERO; h];
    contribution(
        Isa::Scalar,
        Contribution {
            shape: &fixture.shape,
            arena: &flat,
            weights: &fixture.experts[single_choice[0].expert as usize],
            hidden: &fixture.hidden
                [single_choice[0].row as usize * h..(single_choice[0].row as usize + 1) * h],
            routing: single_choice[0].weight,
            rounding: crate::model_spec::SwigluRounding::Twice,
            limit: 0.0,
            routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
            form: Form::Lane8,
        },
        &mut scalar_c1,
        &mut scratch,
    )?;
    assert_eq!(&out_second[h..2 * h], &scalar_c1);

    // 4. Form::Lane8 multi-row (R_e = 10, >4 and >8) bit-exactness across pool (pre-transposed path)
    // on non-64-aligned and 64-aligned widths for both BF16 and FP8.
    let shape = Shape::new(144, 80)?;
    let rows = 10usize;
    let hidden_vec: Vec<bf16> = (0..rows * shape.hidden)
        .map(|i| bf16::from_f32((((i * 29) % 97) as f32 - 48.0) * 0.05))
        .collect();
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 1,
        experts: 1,
        hidden: shape.hidden as u32,
        intermediate: shape.intermediate as u32,
        top_k: 1,
    };
    let fp8_layout = ExpertLayout::new(crate::model_spec::ExpertFormat::Fp8W8a16, &geometry)?;
    let ExpertLayout::Fp8W8a16(fp8_slot) = &fp8_layout else {
        unreachable!()
    };
    let fp8_words = usize::try_from(fp8_layout.slot_bytes() / 2)?;
    let fp8_arena = HostBlocks::new(1, fp8_words)?;
    let mut slot_words = vec![bf16::ZERO; fp8_words];
    let slot_bytes = unsafe {
        std::slice::from_raw_parts_mut(slot_words.as_mut_ptr().cast::<u8>(), fp8_words * 2)
    };
    let valid_codes: Vec<u8> = (0u8..=255).filter(|c| (c & 0x7f) != 0x7f).collect();
    for (i, b) in slot_bytes[..fp8_slot.gate_scale.start as usize]
        .iter_mut()
        .enumerate()
    {
        *b = valid_codes[(i * 37 + 11) % valid_codes.len()];
    }
    for (i, chunk) in slot_bytes[fp8_slot.gate_scale.start as usize..]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .enumerate()
    {
        let s = bf16::from_f32(0.125 + ((i % 7) as f32) * 0.0625);
        chunk.copy_from_slice(&s.to_le_bytes());
    }
    fp8_arena.claim(0)?.slice()?.copy_from_slice(&slot_words);
    let fp8_experts = [ExpertWeights::from_slot(
        shape,
        fp8_arena.block_range(0)?,
        &fp8_layout,
    )?];
    let assigns: Vec<Assignment> = (0..rows)
        .map(|r| Assignment {
            row: r as u32,
            choice: r as u32,
            expert: 0,
            weight: 0.35 + 0.05 * r as f32,
        })
        .collect();
    let fp8_pool = ExpertPool::new(4, shape, rows, rows, Some(fp8_slot.clone()))?;
    let mut fp8_out = vec![bf16::ZERO; rows * shape.hidden];
    fp8_pool.run(Job {
        form: Form::Lane8,
        arena: fp8_arena.clone(),
        hidden: &hidden_vec,
        rows,
        experts: &fp8_experts,
        assignments: &assigns,
        out: &mut fp8_out,
    })?;
    let mut sc = Scratch::new(&shape);
    let fp8_lease = fp8_arena.lease(&[0])?;
    let raw_slot = native_bytes(fp8_lease.read(0)?);
    for (r, a) in assigns.iter().enumerate() {
        let mut want = vec![bf16::ZERO; shape.hidden];
        fp8_contribution(
            Isa::Scalar,
            Fp8Contribution {
                shape: &shape,
                slot: raw_slot,
                slot_layout: fp8_slot,
                hidden: &hidden_vec[r * shape.hidden..(r + 1) * shape.hidden],
                routing: a.weight,
                rounding: crate::model_spec::SwigluRounding::Twice,
                limit: 0.0,
                routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
                form: Form::Lane8,
            },
            &mut want,
            &mut sc,
        )?;
        let got = &fp8_out[r * shape.hidden..(r + 1) * shape.hidden];
        assert!(
            got.iter()
                .zip(&want)
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "FP8 Lane8 multi-row mismatch at row {r}"
        );
    }
    Ok(())
}

#[test]
fn fp8_subnormal_dequant_and_round_match_scalar_across_detected_arm() -> Result<()> {
    let width = 64usize;
    let x: Vec<f32> = (0..width).map(|i| 1.0 + (i as f32) * 0.0625).collect();
    let codes = vec![0x01u8; width];
    // code 0x01 (2^-9) * scale 0x0380 (2^-120) = 2^-129 (BF16 subnormal 0x0010).
    let scale = bf16::from_bits(0x0380);
    let arm = arm_for(Isa::detect())?;
    let scalar = arm_for(Isa::Scalar)?;
    for form in [Form::Lane16, Form::Lane8] {
        let mut got_dot = [0.0f32; 1];
        let mut want_dot = [0.0f32; 1];
        let mut scratch = vec![0.0f32; width];
        unsafe {
            (arm.down_rows_e4m3)(&x, &[0], &codes, scale, &mut got_dot, &mut scratch, form);
            (scalar.down_rows_e4m3)(&x, &[0], &codes, scale, &mut want_dot, &mut scratch, form);
        }
        assert_eq!(got_dot[0].to_bits(), want_dot[0].to_bits());
        assert!(
            got_dot[0] > 0.0,
            "BF16 subnormal product must not flush to 0"
        );
    }
    let subnormals: Vec<f32> = (0..40)
        .map(|i| {
            if i == 17 {
                f32::NAN
            } else {
                f32::from_bits(0x0001_0000 + (i as u32) * 0x0001_0000)
            }
        })
        .collect();
    let mut got_round = vec![bf16::ZERO; subnormals.len()];
    let mut want_round = vec![bf16::ZERO; subnormals.len()];
    unsafe {
        (arm.round)(&subnormals, &mut got_round, Form::Lane16);
        (scalar.round)(&subnormals, &mut want_round, Form::Lane16);
    }
    for (i, (g, w)) in got_round.iter().zip(&want_round).enumerate() {
        if subnormals[i].is_nan() {
            assert!(g.is_nan(), "NaN must remain NaN at index {i}");
        } else {
            assert_eq!(g.to_bits(), w.to_bits(), "round mismatch at index {i}");
        }
    }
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

#[test]
fn finish_rejects_pending_job_from_other_pool_and_leaves_both_pools_usable() -> Result<()> {
    let shape = Shape::new(64, 64)?;
    let arena = build_arena(&shape, 2);
    let experts = [weights(&shape, 0)];
    let hidden: Vec<bf16> = (0..shape.hidden).map(|k| pattern(k, 0.5)).collect();
    let assignments = [Assignment {
        row: 0,
        choice: 0,
        expert: 0,
        weight: 1.0,
    }];
    let pool_a = ExpertPool::new(2, shape, 1, 1, None)?;
    let pool_b = ExpertPool::new(2, shape, 1, 1, None)?;

    let mut expected = vec![bf16::ZERO; shape.hidden];
    pool_a.run(Job {
        form: Form::Lane16,
        arena: arena.clone(),
        hidden: &hidden,
        rows: 1,
        experts: &experts,
        assignments: &assignments,
        out: &mut expected,
    })?;

    let mut out_a = vec![bf16::ZERO; shape.hidden];
    let mut out_b = vec![bf16::ZERO; shape.hidden];
    let pending_a = pool_a.submit(Job {
        form: Form::Lane16,
        arena: arena.clone(),
        hidden: &hidden,
        rows: 1,
        experts: &experts,
        assignments: &assignments,
        out: &mut out_a,
    })?;
    let pending_b = pool_b.submit(Job {
        form: Form::Lane16,
        arena: arena.clone(),
        hidden: &hidden,
        rows: 1,
        experts: &experts,
        assignments: &assignments,
        out: &mut out_b,
    })?;

    let err = pool_b
        .finish(pending_a)
        .expect_err("wrong pool must reject foreign pending job");
    assert!(
        err.to_string().contains("different expert pool"),
        "unexpected error: {err:#}"
    );
    pool_b.finish(pending_b)?;
    assert_eq!(out_b, expected);

    let mut reuse_a = vec![bf16::ZERO; shape.hidden];
    let mut reuse_b = vec![bf16::ZERO; shape.hidden];
    pool_a.run(Job {
        form: Form::Lane16,
        arena: arena.clone(),
        hidden: &hidden,
        rows: 1,
        experts: &experts,
        assignments: &assignments,
        out: &mut reuse_a,
    })?;
    pool_b.run(Job {
        form: Form::Lane16,
        arena,
        hidden: &hidden,
        rows: 1,
        experts: &experts,
        assignments: &assignments,
        out: &mut reuse_b,
    })?;
    assert_eq!(reuse_a, expected);
    assert_eq!(reuse_b, expected);
    Ok(())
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
    let (fp8_slot_bytes, fp8_layout) = fp8_fixture(&shape);
    let mut scratch = Scratch::new(&shape);
    let detected = Isa::detect();
    #[cfg(target_arch = "aarch64")]
    assert_eq!(detected, Isa::Neon, "aarch64 must detect Isa::Neon");

    let mut bf16_lane16 = vec![bf16::ZERO; shape.hidden];
    let mut bf16_lane8 = vec![bf16::ZERO; shape.hidden];
    let mut fp8_lane16 = vec![bf16::ZERO; shape.hidden];
    let mut fp8_lane8 = vec![bf16::ZERO; shape.hidden];
    for (form, bf16_out, fp8_out) in [
        (Form::Lane16, &mut bf16_lane16, &mut fp8_lane16),
        (Form::Lane8, &mut bf16_lane8, &mut fp8_lane8),
    ] {
        let mut scalar_bf16 = vec![bf16::ZERO; shape.hidden];
        let mut scalar_fp8 = vec![bf16::ZERO; shape.hidden];
        contribution(
            Isa::Scalar,
            Contribution {
                form,
                shape: &shape,
                arena: &flat,
                weights: &expert0,
                hidden: &hidden,
                routing,
                rounding: crate::model_spec::SwigluRounding::Twice,
                limit: 0.0,
                routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
            },
            &mut scalar_bf16,
            &mut scratch,
        )?;
        contribution(
            detected,
            Contribution {
                form,
                shape: &shape,
                arena: &flat,
                weights: &expert0,
                hidden: &hidden,
                routing,
                rounding: crate::model_spec::SwigluRounding::Twice,
                limit: 0.0,
                routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
            },
            bf16_out,
            &mut scratch,
        )?;
        assert_eq!(bf16_out, &scalar_bf16, "BF16 {form:?} vs scalar");

        fp8_contribution(
            Isa::Scalar,
            Fp8Contribution {
                form,
                shape: &shape,
                slot: &fp8_slot_bytes,
                slot_layout: &fp8_layout,
                hidden: &hidden,
                routing,
                rounding: crate::model_spec::SwigluRounding::Twice,
                limit: 0.0,
                routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
            },
            &mut scalar_fp8,
            &mut scratch,
        )?;
        fp8_contribution(
            detected,
            Fp8Contribution {
                form,
                shape: &shape,
                slot: &fp8_slot_bytes,
                slot_layout: &fp8_layout,
                hidden: &hidden,
                routing,
                rounding: crate::model_spec::SwigluRounding::Twice,
                limit: 0.0,
                routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
            },
            fp8_out,
            &mut scratch,
        )?;
        assert_eq!(fp8_out, &scalar_fp8, "FP8 {form:?} vs scalar");
    }

    // Planted controls:
    // 1. Direct F32 dot reduction-order control: Lane8 and Lane16 produce distinct F32 bits on
    //    high-dynamic-range cancellation inputs while each matches `Isa::Scalar` bitwise.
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
    assert_ne!(
        dot_bf16_l16.to_bits(),
        dot_bf16_l8.to_bits(),
        "BF16 Lane8 vs Lane16 F32 reduction-order control"
    );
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
    assert_ne!(
        dot_fp8_l16.to_bits(),
        dot_fp8_l8.to_bits(),
        "FP8 Lane8 vs Lane16 F32 reduction-order control"
    );

    // 2. Intra-group Lane8 permutation control: swapping two elements inside each 8-element
    //    group changes the detected-arm Lane8 pretransposed ExpertPool output.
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
    let mut pool_out = vec![bf16::ZERO; shape.hidden];
    pool.run(Job {
        form: Form::Lane8,
        arena: arena.clone(),
        hidden: &hidden,
        rows: 1,
        experts: &experts,
        assignments: &assignment,
        out: &mut pool_out,
    })?;
    assert_eq!(pool_out, bf16_lane8, "pool Lane8 pretranspose vs scalar");
    let mut permuted_out = vec![bf16::ZERO; shape.hidden];
    pool.run(Job {
        form: Form::Lane8,
        arena,
        hidden: &permuted_hidden,
        rows: 1,
        experts: &experts,
        assignments: &assignment,
        out: &mut permuted_out,
    })?;
    let intra_group_diffs = permuted_out
        .iter()
        .zip(&bf16_lane8)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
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
