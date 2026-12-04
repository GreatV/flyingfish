use super::*;

/// A 16-byte aligned stand-in view; the validation never dereferences it.
fn fake<T: Copy, const R: usize>(
    ptr: u64,
    shape: [u32; R],
    stride: [u64; R],
    bytes: u64,
) -> Result<Tensor<T, R>> {
    // SAFETY: the fake pointer is aligned and the extent covers the shape.
    unsafe { Tensor::new(ptr, shape, stride, bytes) }
}

fn residual_input(rows: u32, top_k: u32, hidden: u32) -> Result<MoeCombineResidual> {
    let choices = u64::from(rows) * u64::from(top_k);
    Ok(MoeCombineResidual {
        ids: fake::<i32, 2>(0x1000, [rows, top_k], [u64::from(top_k), 1], choices * 4)?,
        final_active: fake::<u32, 2>(0x2000, [rows, top_k], [u64::from(top_k), 1], choices * 4)?,
        done: fake::<u32, 2>(0x3000, [rows, top_k], [u64::from(top_k), 1], choices * 4)?,
        contributions: fake::<bf16, 3>(
            0x4000,
            [rows, top_k, hidden],
            [u64::from(top_k) * u64::from(hidden), u64::from(hidden), 1],
            choices * u64::from(hidden) * 2,
        )?,
        shared_out: fake::<bf16, 2>(
            0x5000,
            [rows, hidden],
            [u64::from(hidden), 1],
            u64::from(rows) * u64::from(hidden) * 2,
        )?,
        x: fake::<bf16, 2>(
            0x6000,
            [rows, hidden],
            [u64::from(hidden), 1],
            u64::from(rows) * u64::from(hidden) * 2,
        )?,
        shared_expert_gate: Some(fake::<bf16, 1>(
            0x7000,
            [hidden],
            [1],
            u64::from(hidden) * 2,
        )?),
        residual: Some(TensorMut(fake::<bf16, 2>(
            0x8000,
            [rows, hidden],
            [u64::from(hidden), 1],
            u64::from(rows) * u64::from(hidden) * 2,
        )?)),
        y_out: None,
    })
}

fn join_input(rows: u32, hidden: u32) -> Result<MoeJoinRoutedResidual> {
    Ok(MoeJoinRoutedResidual {
        routed_in: fake::<bf16, 2>(
            0x9000,
            [rows, hidden],
            [u64::from(hidden), 1],
            u64::from(rows) * u64::from(hidden) * 2,
        )?,
        shared_out: fake::<bf16, 2>(
            0xa000,
            [rows, hidden],
            [u64::from(hidden), 1],
            u64::from(rows) * u64::from(hidden) * 2,
        )?,
        x: fake::<bf16, 2>(
            0xb000,
            [rows, hidden],
            [u64::from(hidden), 1],
            u64::from(rows) * u64::from(hidden) * 2,
        )?,
        shared_expert_gate: Some(fake::<bf16, 1>(
            0xc000,
            [hidden],
            [1],
            u64::from(hidden) * 2,
        )?),
        residual: Some(TensorMut(fake::<bf16, 2>(
            0xd000,
            [rows, hidden],
            [u64::from(hidden), 1],
            u64::from(rows) * u64::from(hidden) * 2,
        )?)),
        y_out: None,
    })
}

#[test]
fn combine_residual_validation_names_the_failing_view() {
    let input = residual_input(4, 8, 16).unwrap();
    assert_eq!(input.validate().unwrap(), (4, 8, 16));

    let mut sparse_residual = residual_input(4, 8, 16).unwrap();
    sparse_residual.residual = Some(TensorMut(
        fake::<bf16, 2>(0x8000, [4, 16], [32, 1], 4 * 32 * 2).unwrap(),
    ));
    let error = sparse_residual.validate().unwrap_err().to_string();
    assert!(error.contains("residual must be dense"), "{error}");

    let mut wrong_contributions = residual_input(4, 8, 16).unwrap();
    wrong_contributions.contributions =
        fake::<bf16, 3>(0x4000, [4, 8, 8], [64, 8, 1], 4 * 8 * 8 * 2).unwrap();
    let error = wrong_contributions.validate().unwrap_err().to_string();
    assert!(error.contains("contributions must be dense"), "{error}");

    let mut wide_gate = residual_input(4, 8, 16).unwrap();
    wide_gate.shared_expert_gate = Some(fake::<bf16, 1>(0x7000, [8], [1], 16).unwrap());
    let error = wide_gate.validate().unwrap_err().to_string();
    assert!(error.contains("shared gate must be dense"), "{error}");

    let mut aliased = residual_input(4, 8, 16).unwrap();
    aliased.residual = Some(TensorMut(
        fake::<bf16, 2>(0x4000, [4, 16], [16, 1], 4 * 8 * 16 * 2).unwrap(),
    ));
    let error = aliased.validate().unwrap_err().to_string();
    assert!(error.contains("tensors overlap"), "{error}");
}

#[test]
fn join_routed_residual_validation_names_the_failing_view() {
    let input = join_input(4, 16).unwrap();
    assert_eq!(input.validate().unwrap(), (4, 16));

    let mut aliased = join_input(4, 16).unwrap();
    aliased.residual = Some(TensorMut(
        fake::<bf16, 2>(0x9000, [4, 16], [16, 1], 4 * 16 * 2).unwrap(),
    ));
    let error = aliased.validate().unwrap_err().to_string();
    assert!(error.contains("tensors overlap"), "{error}");

    let mut sparse = join_input(4, 16).unwrap();
    sparse.shared_out = fake::<bf16, 2>(0xa000, [4, 16], [32, 1], 4 * 32 * 2).unwrap();
    let error = sparse.validate().unwrap_err().to_string();
    assert!(error.contains("shared_out must be dense"), "{error}");
}

#[test]
fn routed_output_spans_and_signed_index_bounds() -> Result<()> {
    let inputs = residual_input(4, 2, 16)?;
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
    join.scale = Some(fake(join.y.0.ptr + 16, [4, 1], [1, 1], 8)?);
    assert!(join.validate().is_err());
    let scale = fake(0xa000, [4, 1], [1, 1], 8)?;
    let mut combine = MoeCombine {
        ids: inputs.ids,
        final_active: inputs.final_active,
        done: inputs.done,
        contributions: inputs.contributions,
        shared_out: inputs.shared_out,
        x: inputs.x,
        shared_expert_gate: inputs.shared_expert_gate,
        scale: Some(TensorMut(scale)),
        y: TensorMut(fake(0x8000, [4, 16], [16, 1], 128)?),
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

fn ascending_order(ids: &[i32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..ids.len()).collect();
    order.sort_by_key(|&choice| ids[choice]);
    order
}

fn routed_sum(
    contributions: &[bf16],
    row: usize,
    top_k: usize,
    hidden: usize,
    order: &[usize],
    lanes: usize,
) -> Vec<f32> {
    let mut acc = vec![0.0f32; hidden];
    for &choice in order {
        let src = &contributions[(row * top_k + choice) * hidden..][..hidden];
        let mut d0 = 0;
        while d0 < hidden {
            let width = lanes.min(hidden - d0);
            let mut group = [0.0f32; 8];
            for j in 0..width {
                group[j] = src[d0 + j].to_f32();
            }
            for j in 0..width {
                acc[d0 + j] += group[j];
            }
            d0 += width;
        }
    }
    acc
}

#[test]
fn scalar_and_group_routed_sums_match_the_fp64_oracle() {
    // hidden = 10 is not a multiple of eight: the group path runs the
    // first eight elements and the scalar path the remaining two.
    let (rows, top_k, hidden) = (2usize, 4usize, 10usize);
    let mut contributions = vec![bf16::ZERO; rows * top_k * hidden];
    for (index, value) in contributions.iter_mut().enumerate() {
        // Powers of two keep the FP32 and FP64 sums exact.
        *value = bf16::from_f32(0.5f32.powi((index % 5) as i32 - 2));
    }
    let ids: Vec<i32> = vec![5, 2, 7, 1, 9, 0, 4, 6];
    for row in 0..rows {
        let order = ascending_order(&ids[row * top_k..(row + 1) * top_k]);
        let scalar = routed_sum(&contributions, row, top_k, hidden, &order, 1);
        let grouped = routed_sum(&contributions, row, top_k, hidden, &order, 8);
        let mut oracle = vec![0.0f64; hidden];
        for &choice in &order {
            let src = &contributions[(row * top_k + choice) * hidden..][..hidden];
            for (value, addend) in oracle.iter_mut().zip(src) {
                *value += addend.to_f64();
            }
        }
        for (d, ((scalar, grouped), oracle)) in scalar.iter().zip(&grouped).zip(&oracle).enumerate()
        {
            assert_eq!(
                scalar.to_bits(),
                grouped.to_bits(),
                "row {row} element {d} differs between the scalar and group paths"
            );
            assert_eq!(
                bf16::from_f32(*scalar).to_bits(),
                bf16::from_f32(*oracle as f32).to_bits(),
                "row {row} element {d} differs from the FP64 oracle"
            );
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU, include the sm_86 cubin for the warp-ranked path on Ada"]
fn combine_warp_order_gpu() -> Result<()> {
    use crate::backend::cuda::Device;
    use anyhow::Context;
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
        for k in [3i32, 8, 32] {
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
