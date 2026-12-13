#[cfg(any(feature = "cuda", feature = "rocm"))]
use super::super::*;

#[cfg(all(test, feature = "cuda"))]
fn shared_activation_gate(half: bool) -> Result<()> {
    use crate::backend::gpu::testing;
    use crate::backend::gpu::{Device, DevicePtr};
    use crate::model_spec::{RoutedWeightBoundary, SwigluRounding};
    crate::test_support::gpu_window("GPU window not granted")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let arch = &device.info.arch;
    let (h, i) = (512u32, 256u32);
    ensure!(
        half || !arch.fp16_stored_half(),
        "native BF16 control requires sm80 or newer"
    );
    let ops = if half {
        let (skinny, act) =
            if arch.is_sm75() {
                (
                    cubin::module(&device.ctx, "gemm_skinny")?,
                    cubin::module(&device.ctx, "act")?,
                )
            } else {
                let file = std::env::var_os("FF_MOE_SM75_ACT_PTX")
                    .context("missing compute_75 activation PTX")?;
                let act = device.ctx.load_module(cudarc::nvrtc::Ptx::from_file(
                    std::path::PathBuf::from(file),
                ))?;
                (cubin::module(&device.ctx, "gemm_skinny_fp16")?, act)
            };
        DecodeOps::invariant_with_modules(
            &device.ctx,
            SwigluRounding::Once,
            RoutedWeightBoundary::AfterDownBf16,
            (skinny, act),
            true,
            true,
        )?
    } else {
        DecodeOps::new_invariant_with_boundaries(
            &device.ctx,
            SwigluRounding::Once,
            RoutedWeightBoundary::AfterDownBf16,
        )?
    };
    ensure!(ops.shared_act_fault.is_some() == half);
    let word = |v| testing::physical_half(v, half);
    let mut host = vec![bf16::ZERO; (h * i) as usize];
    host[0] = word(65.25);
    let gate = s.clone_htod(&host)?;
    host[0] = word(1004.0);
    let up = s.clone_htod(&host)?;
    let down = s.alloc_zeros::<bf16>((h * i) as usize)?;
    let mut x = s.alloc_zeros::<bf16>(h as usize)?;
    let ids = s.alloc_zeros::<i32>(1)?;
    let active = s.alloc_zeros::<u32>(1)?;
    let routed = s.alloc_zeros::<bf16>(1)?;
    let slots = s.alloc_zeros::<u64>(1)?;
    let shared = s.alloc_zeros::<bf16>(h as usize)?;
    let contrib = s.alloc_zeros::<bf16>(h as usize)?;
    let done = s.alloc_zeros::<u32>(1)?;
    let temp = s.alloc_zeros::<u8>(decode_scratch_bytes(1, 1, i as usize) as usize)?;
    let scratch = Scratch {
        ptr: temp.device_ptr(s).0,
        bytes: temp.len() as u64,
    };
    let mut shared_out = testing::dense_mut(&shared, s, 1, h)?;
    let mut done = testing::dense_mut(&done, s, 1, 1)?;
    let input = MoeDecode {
        x: testing::dense(&x, s, 1, h)?,
        ids: testing::dense(&ids, s, 1, 1)?,
        active: testing::dense(&active, s, 1, 1)?,
        weights: testing::dense(&routed, s, 1, 1)?,
        slots_gate_up: testing::view(&slots, s, [1], [1])?,
        slots_down: testing::view(&slots, s, [1], [1])?,
        slot_valid: testing::view(&active, s, [1], [1])?,
        slot_generation: testing::view(&slots, s, [1], [1])?,
        assignment_gen: testing::dense(&slots, s, 1, 1)?,
        shared_gate: testing::dense(&gate, s, i, h)?,
        shared_up: testing::dense(&up, s, i, h)?,
        shared_down: testing::dense(&down, s, h, i)?,
        shared_expert_gate: None,
        contributions: testing::view(&contrib, s, [1, 1, h], [h.into(), h.into(), 1])?,
        shared_out: &mut shared_out,
        done: &mut done,
    };
    let run = || ops.contribute_shared(s, &input, &scratch, i, false);
    run()?;
    let graph = testing::capture(s, run)?;
    for replay in [false, true] {
        for signal in [1.0, 0.0] {
            s.memcpy_htod(&[word(signal)], &mut x.slice_mut(..1))?;
            let result = if replay { graph.launch() } else { run() };
            if half && signal == 1.0 {
                let err = result.expect_err("hidden shared SwiGLU overflow accepted");
                ensure!(
                    format!("{err:#}").contains("invariant shared SwiGLU"),
                    "{err:#}"
                );
            } else {
                result?;
                ensure!(s.clone_dtoh(&shared)?.iter().all(|v| v.to_bits() == 0));
            }
        }
    }
    println!("SHARED_ACT_FAULT_PASS sm={arch} physical_half={half} eager=1 replay=1 recovery=1");
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
#[test]
#[ignore = "requires native BF16 hardware"]
fn shared_activation_native_gpu() -> Result<()> {
    shared_activation_gate(false)
}

#[cfg(all(test, feature = "cuda"))]
#[test]
#[ignore = "requires a GPU window; newer GPUs use compute_75 activation PTX"]
fn shared_activation_fault_gpu() -> Result<()> {
    shared_activation_gate(true)
}

#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
#[test]
#[ignore = "requires a GPU window"]
fn invariant_bf16_lane16_shared_decode_gpu() -> Result<()> {
    use crate::backend::gpu::ops::moe::reference;
    use crate::backend::gpu::testing;
    use crate::backend::{
        cpu::expert_ffn as cpu,
        gpu::{Device, DevicePtr},
    };
    use crate::model_spec::{RoutedWeightBoundary, SwigluRounding};
    crate::test_support::gpu_window("GPU window not granted")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let mut fx = reference::fixture(reference::MoeDims::new(2, 6, 4, 512, 256), 7);
    let (rows, e, k, h, i) = (
        fx.dims.rows,
        fx.dims.experts,
        fx.dims.top_k,
        fx.dims.hidden,
        fx.dims.inter,
    );
    // Col 0 and col 8 share lane 0 in lane8 (cancelling 2^24) but sit 8 lanes apart in lane16.
    fx.x[0] = bf16::ONE;
    fx.x[1] = bf16::ONE;
    fx.x[8] = bf16::ONE;
    fx.shared_gate[0] = bf16::from_f32(16_777_216.0);
    fx.shared_gate[1] = bf16::ONE;
    fx.shared_gate[8] = bf16::from_f32(-16_777_216.0);
    let ops = DecodeOps::invariant_with_modules(
        &device.ctx,
        SwigluRounding::Once,
        RoutedWeightBoundary::AfterDownBf16,
        (
            cubin::module(&device.ctx, "gemm_skinny")?,
            cubin::module(&device.ctx, "act")?,
        ),
        #[cfg(feature = "cuda")]
        false,
        false,
    )?;
    let x = s.clone_htod(&fx.x)?;
    let gu = s.clone_htod(&fx.gate_up)?;
    let dn = s.clone_htod(&fx.down)?;
    let shared_gate = s.clone_htod(&fx.shared_gate)?;
    let shared_up = s.clone_htod(&fx.shared_up)?;
    let shared_down = s.clone_htod(&fx.shared_down)?;
    let ids = vec![0i32, 3, 2, 5, 1, 4, 0, 2];
    let weights = vec![
        bf16::from_f32(0.125),
        bf16::from_f32(0.25),
        bf16::from_f32(0.375),
        bf16::from_f32(0.25),
        bf16::from_f32(0.2),
        bf16::from_f32(0.3),
        bf16::from_f32(0.1),
        bf16::from_f32(0.4),
    ];
    let ids_dev = s.clone_htod(&ids)?;
    let active_dev = s.clone_htod(&vec![1u32; rows * k])?;
    let weights_dev = s.clone_htod(&weights)?;
    let agen_dev = s.clone_htod(&vec![1u64; rows * k])?;
    let table = testing::slots(
        s,
        e,
        gu.device_ptr(s).0,
        (2 * i * h * 2) as u64,
        dn.device_ptr(s).0,
        (h * i * 2) as u64,
    )?;
    let temp = s.alloc_zeros::<u8>(decode_scratch_bytes(rows, k, i) as usize)?;
    let scratch = Scratch {
        ptr: temp.device_ptr(s).0,
        bytes: temp.len() as u64,
    };
    let shape = cpu::Shape::new(h, i)?;
    let mut cpu_scratch = cpu::Scratch::new(&shape);
    let mut shared_arena = fx.shared_gate.clone();
    shared_arena.extend_from_slice(&fx.shared_up);
    shared_arena.extend_from_slice(&fx.shared_down);
    let shared_weights = cpu::ExpertWeights {
        gate_up: 0..2 * i * h,
        gate_up_stride: h,
        down: 2 * i * h..2 * i * h + h * i,
        down_stride: i,
    };
    let mut expected_shared = vec![bf16::ZERO; rows * h];
    let mut lane8_shared = vec![bf16::ZERO; rows * h];
    for r in 0..rows {
        for (form, dst) in [
            (cpu::Form::Lane16, &mut expected_shared),
            (cpu::Form::Lane8, &mut lane8_shared),
        ] {
            cpu::contribution(
                cpu::Isa::detect(),
                cpu::Contribution {
                    form,
                    shape: &shape,
                    arena: &shared_arena,
                    weights: &shared_weights,
                    hidden: &fx.x[r * h..(r + 1) * h],
                    routing: 1.0,
                    rounding: SwigluRounding::Once,
                    limit: 0.0,
                    routed_weight: RoutedWeightBoundary::AfterDownBf16,
                },
                &mut dst[r * h..(r + 1) * h],
                &mut cpu_scratch,
            )?;
        }
    }
    let lane8_diff = expected_shared
        .iter()
        .zip(&lane8_shared)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    ensure!(
        lane8_diff > 0 && expected_shared.iter().any(|v| v.to_bits() != 0),
        "shared fixture must distinguish lane16 from lane8 and carry non-zero signal"
    );
    let mut routed_arena = fx.gate_up.clone();
    routed_arena.extend_from_slice(&fx.down);
    let mut expected_routed = vec![bf16::ZERO; rows * k * h];
    for r in 0..rows {
        for c in 0..k {
            let a = r * k + c;
            let ex = ids[a] as usize;
            cpu::contribution(
                cpu::Isa::detect(),
                cpu::Contribution {
                    form: cpu::Form::Lane16,
                    shape: &shape,
                    arena: &routed_arena,
                    weights: &cpu::ExpertWeights {
                        gate_up: ex * 2 * i * h..(ex + 1) * 2 * i * h,
                        gate_up_stride: h,
                        down: fx.gate_up.len() + ex * h * i..fx.gate_up.len() + (ex + 1) * h * i,
                        down_stride: i,
                    },
                    hidden: &fx.x[r * h..(r + 1) * h],
                    routing: weights[a].to_f32(),
                    rounding: SwigluRounding::Once,
                    limit: 0.0,
                    routed_weight: RoutedWeightBoundary::AfterDownBf16,
                },
                &mut expected_routed[a * h..(a + 1) * h],
                &mut cpu_scratch,
            )?;
        }
    }
    let run_mode = |n: u32, shared_only: bool| -> Result<(Vec<bf16>, Vec<bf16>, Vec<u32>)> {
        let marker = bf16::from_bits(0x7fc1);
        let contrib_dev = s.clone_htod(&vec![marker; n as usize * k * h])?;
        let shared_dev = s.alloc_zeros::<bf16>(n as usize * h)?;
        let done_init = if shared_only { 7u32 } else { 0u32 };
        let done_dev = s.clone_htod(&vec![done_init; n as usize * k])?;
        let invalid_slots = s.alloc_zeros::<u32>(e)?;
        let mut shared_out = testing::dense_mut(&shared_dev, s, n, h as u32)?;
        let mut done = testing::dense_mut(&done_dev, s, n, k as u32)?;
        let input = MoeDecode {
            x: testing::dense(&x, s, rows as u32, h as u32)?.prefix_rows(n)?,
            ids: testing::dense(&ids_dev, s, rows as u32, k as u32)?.prefix_rows(n)?,
            active: testing::dense(&active_dev, s, rows as u32, k as u32)?.prefix_rows(n)?,
            weights: testing::dense(&weights_dev, s, rows as u32, k as u32)?.prefix_rows(n)?,
            slots_gate_up: testing::view(&table.gate_up, s, [e as u32], [1])?,
            slots_down: testing::view(&table.down, s, [e as u32], [1])?,
            slot_valid: testing::view(
                if shared_only {
                    &invalid_slots
                } else {
                    &table.valid
                },
                s,
                [e as u32],
                [1],
            )?,
            slot_generation: testing::view(&table.generation, s, [e as u32], [1])?,
            assignment_gen: testing::dense(&agen_dev, s, rows as u32, k as u32)?.prefix_rows(n)?,
            shared_gate: testing::dense(&shared_gate, s, i as u32, h as u32)?,
            shared_up: testing::dense(&shared_up, s, i as u32, h as u32)?,
            shared_down: testing::dense(&shared_down, s, h as u32, i as u32)?,
            shared_expert_gate: None,
            contributions: testing::view(
                &contrib_dev,
                s,
                [n, k as u32, h as u32],
                [(k * h) as u64, h as u64, 1],
            )?,
            shared_out: &mut shared_out,
            done: &mut done,
        };
        if shared_only {
            ops.contribute_shared(s, &input, &scratch, i as u32, false)?;
        } else {
            ops.contribute(s, &input, &scratch, i as u32)?;
        }
        s.synchronize()?;
        Ok((
            s.clone_dtoh(&contrib_dev)?,
            s.clone_dtoh(&shared_dev)?,
            s.clone_dtoh(&done_dev)?,
        ))
    };
    for n in [1u32, rows as u32] {
        let (all_c, all_s, all_d) = run_mode(n, false)?;
        let routed_mm = all_c
            .iter()
            .zip(&expected_routed[..n as usize * k * h])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let shared_mm = all_s
            .iter()
            .zip(&expected_shared[..n as usize * h])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        ensure!(
            routed_mm == 0 && shared_mm == 0 && all_d.iter().all(|&d| d == 1),
            "LaunchMode::All rows={n} routed_mm={routed_mm} shared_mm={shared_mm}"
        );
        let (only_c, only_s, only_d) = run_mode(n, true)?;
        let only_mm = only_s
            .iter()
            .zip(&expected_shared[..n as usize * h])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        ensure!(
            only_mm == 0
                && only_c.iter().all(|v| v.to_bits() == 0x7fc1)
                && only_d.iter().all(|&d| d == 7),
            "LaunchMode::Shared rows={n} shared_mm={only_mm}"
        );
    }
    println!(
        "PASS INVARIANT_BF16_LANE16_SHARED rows=1,2 all=0 shared_only=0 lane8_control_diff={lane8_diff}"
    );
    Ok(())
}
