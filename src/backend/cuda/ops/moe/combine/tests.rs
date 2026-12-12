use super::*;
use crate::test_support::w4a8::{fake, fake_mut};
#[cfg(feature = "cuda")]
use anyhow::Context;

fn residual_input(rows: u32, top_k: u32, hidden: u32) -> MoeCombineResidual {
    MoeCombineResidual {
        ids: fake([rows, top_k], 0x1000),
        final_active: fake([rows, top_k], 0x2000),
        done: fake([rows, top_k], 0x3000),
        contributions: fake([rows, top_k, hidden], 0x4000),
        shared_out: fake([rows, hidden], 0x5000),
        x: fake([rows, hidden], 0x6000),
        shared_expert_gate: Some(fake([hidden], 0x7000)),
        residual: Some(fake_mut([rows, hidden], 0x8000)),
        y_out: None,
    }
}

#[test]
fn routed_output_spans_and_signed_index_bounds() -> Result<()> {
    let mut inputs = residual_input(4, 2, 16);
    assert_eq!(inputs.validate()?, (4, 2, 16));
    inputs.residual = Some(fake_mut([4, 16], 0x4000));
    assert!(inputs.validate().is_err());
    inputs.residual = Some(fake_mut([4, 16], 0x8000));

    let mut join_res = MoeJoinRoutedResidual {
        routed_in: fake([4, 16], 0x9000),
        shared_out: fake([4, 16], 0xa000),
        x: fake([4, 16], 0xb000),
        shared_expert_gate: Some(fake([16], 0xc000)),
        residual: Some(fake_mut([4, 16], 0xd000)),
        y_out: None,
    };
    assert_eq!(join_res.validate()?, (4, 16));
    join_res.residual = Some(fake_mut([4, 16], 0x9000));
    assert!(join_res.validate().is_err());

    let mut routed = MoeCombineRouted {
        ids: inputs.ids,
        done: inputs.done,
        final_active: inputs.final_active,
        contributions: inputs.contributions,
        routed_out: inputs.residual.unwrap(),
    };
    routed.validate()?;
    routed.routed_out.0.ptr = routed.ids.ptr + 16;
    assert!(routed.validate().is_err());
    let mut join = MoeJoinRouted {
        routed_in: inputs.shared_out,
        shared_out: inputs.shared_out,
        scale: None,
        y: TensorMut(inputs.x),
    };
    join.validate()?;
    join.scale = Some(fake([4, 1], join.y.0.ptr + 16));
    assert!(join.validate().is_err());
    let scale = fake([4, 1], 0xa000);
    let mut combine = MoeCombine {
        ids: inputs.ids,
        final_active: inputs.final_active,
        done: inputs.done,
        contributions: inputs.contributions,
        shared_out: inputs.shared_out,
        x: inputs.x,
        shared_expert_gate: inputs.shared_expert_gate,
        scale: Some(TensorMut(scale)),
        y: fake_mut([4, 16], 0x8000),
    };
    combine.validate()?;
    for ptr in [
        inputs.ids.ptr,
        inputs.final_active.ptr,
        inputs.done.ptr,
        inputs.contributions.ptr,
        inputs.shared_out.ptr,
        scale.ptr,
    ] {
        combine.y.0.ptr = ptr - 16;
        assert!(combine.validate().is_err());
    }
    routed_index_extent(1 << 26, 32)?;
    assert!(routed_index_extent((1 << 26) + 1, 32).is_err());
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU, include the sm_86 cubin for the warp-ranked path on Ada"]
fn combine_warp_order_gpu() -> Result<()> {
    use crate::backend::cuda::Device;
    use cudarc::nvrtc::Ptx;

    let device = Device::new(0)?;
    let stream = &device.stream;
    let arch = cubin::capability(&device.ctx)?;
    let mut arches = vec![arch];
    if arch == 89 {
        arches.push(86);
    }
    let rows = 3i32;
    let hidden = 520i64;
    let null = 0u64;
    let hidden_blocks = (hidden as i32 + 255) / 256;
    let shared = stream.alloc_zeros::<bf16>(rows as usize * hidden as usize)?;
    let x = stream.alloc_zeros::<bf16>(rows as usize * hidden as usize)?;
    let scale = stream.clone_htod(&vec![bf16::ONE; rows as usize])?;
    for sm in arches {
        let bytes = cubin::bytes("moe_combine", sm)
            .with_context(|| format!("missing sm_{sm} MoE combine cubin"))?;
        let module = device.ctx.load_module(Ptx::from_binary(bytes.to_vec()))?;
        for k in [3i32, 32] {
            let slots = (rows * k) as usize;
            let last = k as usize - 1;
            let mut ids = vec![-1i32; slots];
            let mut mask = vec![0u32; slots];
            for (row, keys) in [[2, 0, 1], [7, 7, 7]].into_iter().enumerate() {
                for (c, key) in [0, 1, last].into_iter().zip(keys) {
                    ids[row * k as usize + c] = key;
                    mask[row * k as usize + c] = 1;
                }
            }
            let ids = stream.clone_htod(&ids)?;
            let done = stream.clone_htod(&mask)?;
            let active = stream.clone_htod(&mask)?;
            for name in [
                "moe_combine",
                "moe_combine_ungated",
                "moe_combine_routed",
                "moe_combine_routed_vector",
                "moe_combine_residual",
                "moe_combine_residual_scalar",
                "moe_combine_bf16",
            ] {
                let physical_half = sm < 80 && name == "moe_combine_bf16";
                let encode = |value| {
                    if physical_half {
                        bf16::from_bits(half::f16::from_f32(value).to_bits())
                    } else {
                        bf16::from_f32(value)
                    }
                };
                let large = if physical_half {
                    2048.0
                } else if name == "moe_combine_bf16" {
                    256.0
                } else {
                    16777216.0
                };
                let mut values = vec![bf16::NAN; slots * hidden as usize];
                for row in 0..2 {
                    for (c, v) in [0, 1, last].into_iter().zip([-large, large, 1.0]) {
                        let start = (row * k as usize + c) * hidden as usize;
                        values[start..start + hidden as usize].fill(encode(v));
                    }
                }
                let values = stream.clone_htod(&values)?;
                let mut output = stream.alloc_zeros::<bf16>(rows as usize * hidden as usize)?;
                let function = module.load_function(name)?;
                let mut launch = stream.launch_builder(&function);
                let residual = name.starts_with("moe_combine_residual");
                let scalar = name == "moe_combine_residual_scalar";
                launch.arg(&values);
                if !name.starts_with("moe_combine_routed") {
                    launch.arg(&shared);
                }
                if name == "moe_combine" {
                    launch.arg(&scale);
                }
                if residual {
                    launch.arg(&null).arg(&x).arg(&hidden);
                }
                launch.arg(&ids).arg(&done).arg(&active).arg(&mut output);
                if scalar {
                    launch.arg(&null);
                }
                launch.arg(&rows).arg(&k).arg(&hidden);
                let blocks = if scalar {
                    launch.arg(&hidden_blocks);
                    rows * hidden_blocks
                } else {
                    rows
                };
                // SAFETY: each input covers three rows and every active choice has a full hidden row.
                unsafe {
                    launch.launch(grid(blocks as usize, 256))?;
                }
                let actual = stream.clone_dtoh(&output)?;
                let expected = [bf16::ZERO, encode(1.0), bf16::ZERO];
                for (row, word) in expected.into_iter().enumerate() {
                    ensure!(
                        actual[row * hidden as usize..(row + 1) * hidden as usize]
                            .iter()
                            .all(|v| v.to_bits() == word.to_bits()),
                        "{name} sm_{sm} row={row} top_k={k} stable order differs"
                    );
                }
            }
        }
        eprintln!(
            "PASS sm_{sm} seven sorted combines, three top-k extents, stable ties and empty mask"
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn moe_combine_fp16_fault_controls_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = crate::backend::cuda::Device::new(0)?;
    if !device.info.arch.fp16_stored_half() {
        return Ok(());
    }
    device.finish_upload()?;
    let s = &device.stream;
    let pack = |v: f32| bf16::from_bits(half::f16::from_f32(v).to_bits());
    let (rows, top_k, hidden) = (1usize, 1usize, 16usize);
    let ops = CombineOps::for_decode(&device.ctx, true)?;
    let ids = s.clone_htod(&[0i32; 1])?;
    let done = s.clone_htod(&[1u32; 1])?;
    let active = s.clone_htod(&[1u32; 1])?;
    let x_zero = s.alloc_zeros::<bf16>(rows * hidden)?;
    let res_out = s.alloc_zeros::<bf16>(rows * hidden)?;
    let view1 = |buf: &crate::backend::gpu::CudaSlice<bf16>| {
        crate::backend::cuda::contracts::view(
            buf,
            s,
            0,
            [rows as u32, hidden as u32],
            [hidden as u64, 1],
        )
    };
    let view3 = |buf: &crate::backend::gpu::CudaSlice<bf16>| {
        crate::backend::cuda::contracts::view(
            buf,
            s,
            0,
            [rows as u32, top_k as u32, hidden as u32],
            [(top_k * hidden) as u64, hidden as u64, 1],
        )
    };
    let run_res = |contrib: &crate::backend::gpu::CudaSlice<bf16>,
                   shared: &crate::backend::gpu::CudaSlice<bf16>,
                   graph: bool|
     -> Result<()> {
        let launch = || {
            ops.combine_residual(
                s,
                &MoeCombineResidual {
                    ids: crate::backend::cuda::contracts::view(&ids, s, 0, [1, 1], [1, 1])?,
                    final_active: crate::backend::cuda::contracts::view(
                        &active,
                        s,
                        0,
                        [1, 1],
                        [1, 1],
                    )?,
                    done: crate::backend::cuda::contracts::view(&done, s, 0, [1, 1], [1, 1])?,
                    contributions: view3(contrib)?,
                    shared_out: view1(shared)?,
                    x: view1(&x_zero)?,
                    shared_expert_gate: None,
                    residual: None,
                    y_out: Some(TensorMut(view1(&res_out)?)),
                },
                1,
            )
        };
        if graph {
            crate::backend::cuda::testing::capture(s, launch)?.launch()?;
        } else {
            launch()?;
        }
        Ok(())
    };
    let ok = s.clone_htod(&vec![pack(65504.0); hidden])?;
    let zero = s.alloc_zeros::<bf16>(hidden)?;
    run_res(&ok, &zero, false)?;
    run_res(&ok, &zero, true)?;
    for (label, a, b) in [
        ("pos_overflow", pack(65504.0), pack(65504.0)),
        ("neg_overflow", pack(-65504.0), pack(-65504.0)),
        ("nan", bf16::from_bits(0x7e00), pack(0.0)),
        ("pos_inf", bf16::from_bits(0x7c00), pack(0.0)),
    ] {
        let ba = s.clone_htod(&vec![a; hidden])?;
        let bb = s.clone_htod(&vec![b; hidden])?;
        for graph in [false, true] {
            let err = run_res(&ba, &bb, graph).expect_err("MoE combine overflow escaped");
            ensure!(
                format!("{err:#}").contains("MoE combine FP16 output is non-finite or above 65504"),
                "unexpected MoE combine error {label} graph={graph}: {err:#}"
            );
            run_res(&ok, &zero, graph)?;
        }
    }
    Ok(())
}
