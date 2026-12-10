use super::*;

#[test]
fn silu_mul_launch_guards_reject_unaligned_and_odd_extents() -> Result<()> {
    let ok_split =
        super::super::super::ops::common::silu_mul_split_grid(17 * 6144, 0x1000, 0x2000, 0x3000)?;
    ensure!(ok_split.grid_dim.0 == ((17 * 6144 / 8) as u32).div_ceil(256));
    ensure!(
        super::super::super::ops::common::silu_mul_split_grid(
            17 * 6144 + 4,
            0x1000,
            0x2000,
            0x3000
        )
        .is_err()
    );
    ensure!(
        super::super::super::ops::common::silu_mul_split_grid(17 * 6144, 0x1002, 0x2000, 0x3000)
            .is_err()
    );
    let ok_packed = super::super::super::ops::common::silu_mul_grid(17, 6144, 0x1000, 0x2000)?;
    ensure!(ok_packed.grid_dim.0 == ((17 * 6144 / 8) as u32).div_ceil(256));
    ensure!(super::super::super::ops::common::silu_mul_grid(17, 6148, 0x1000, 0x2000).is_err());
    ensure!(super::super::super::ops::common::silu_mul_grid(17, 6144, 0x1002, 0x2000).is_err());
    Ok(())
}

#[test]
#[ignore = "requires a GPU and FF_GEMMA4_FIXTURES"]
fn gelu_tanh_gated_activation_matches_the_definition_gpu() -> Result<()> {
    use super::super::super::engine::contracts::TensorMut;
    use super::super::super::engine::contracts::view;
    use super::super::super::ops::common::CommonOpsRef;
    use super::super::super::ops::common::GeluMode;
    use crate::backend::gpu::DevicePtr;
    if let Ok(case) = std::env::var("FF_ACT_TRAP_CHILD") {
        let device = Device::new(0)?;
        let s = &device.stream;
        let module = cubin::module(&device.ctx, "act")?;
        let fused = module.load_function("silu_mul")?;
        let buf = s.alloc_zeros::<bf16>(64)?;
        let ptr = buf.device_ptr(s).0;
        let (gu, y, rows, dim, mode) = match case.as_str() {
            "odd_dim" => (ptr, ptr + 64, 1i32, 12i32, 0i32),
            "unaligned" => (ptr + 2, ptr + 64, 1i32, 8i32, 0i32),
            "zero_rows" => (ptr, ptr + 64, 0i32, 8i32, 0i32),
            "bad_mode" => (ptr, ptr + 64, 1i32, 8i32, 4i32),
            other => anyhow::bail!("unknown FF_ACT_TRAP_CHILD={other}"),
        };
        unsafe {
            s.launch_builder(&fused)
                .arg(&gu)
                .arg(&y)
                .arg(&rows)
                .arg(&dim)
                .arg(&mode)
                .launch(flat(1))?;
        }
        if s.synchronize().is_err() {
            std::process::exit(3);
        }
        anyhow::bail!("silu_mul trap child {case} did not trap");
    }
    let device = Device::new(0)?;
    if device.info.arch.fp16_stored_half() {
        println!(
            "SKIP gelu_tanh_gated_activation_matches_the_definition_gpu cells=silu_mul,silu_mul_split,gelu_tanh_mul: {} uses FP16 half storage; Gemma4 BF16 fixture cells require sm80+",
            device.info.arch
        );
        drop(device);
    } else {
        let s = &device.stream;
        let module = cubin::module(&device.ctx, "act")?;
        let fused = module.load_function("silu_mul")?;
        let split = module.load_function("silu_mul_split")?;
        let data = fixture("act.safetensors")?;
        let (mut cases, mut defects, mut undetected) = (0, 0, 0);
        for (rows, dim) in [(17usize, 256usize), (64, 12288)] {
            let key = format!("r{rows}.d{dim}");
            let gate_host = tensor(&data, &format!("{key}.gate"))?;
            let up_host = tensor(&data, &format!("{key}.up"))?;
            let reference = tensor(&data, &format!("{key}.out"))?;
            let packed: Vec<bf16> = (0..rows)
                .flat_map(|r| {
                    gate_host[r * dim..(r + 1) * dim]
                        .iter()
                        .chain(&up_host[r * dim..(r + 1) * dim])
                        .copied()
                })
                .collect();
            let packed = s.clone_htod(&packed)?;
            let (gate, up) = (s.clone_htod(gate_host)?, s.clone_htod(up_host)?);
            let run = |mode: i32| -> Result<(Vec<bf16>, Vec<bf16>)> {
                let mut y = s.alloc_zeros::<bf16>(rows * dim)?;
                let mut z = s.alloc_zeros::<bf16>(rows * dim)?;
                let fused_cfg = super::super::super::ops::common::silu_mul_grid(
                    rows,
                    dim,
                    packed.device_ptr(s).0,
                    y.device_ptr(s).0,
                )?;
                let (split_gate, split_up, split_mode) = if mode == 3 {
                    (&up, &gate, 0i32)
                } else {
                    (&gate, &up, mode)
                };
                let split_cfg = super::super::super::ops::common::silu_mul_split_grid(
                    rows * dim,
                    split_gate.device_ptr(s).0,
                    split_up.device_ptr(s).0,
                    z.device_ptr(s).0,
                )?;
                unsafe {
                    s.launch_builder(&fused)
                        .arg(&packed)
                        .arg(&mut y)
                        .arg(&(rows as i32))
                        .arg(&(dim as i32))
                        .arg(&mode)
                        .launch(fused_cfg)?;
                    s.launch_builder(&split)
                        .arg(split_gate)
                        .arg(split_up)
                        .arg(&mut z)
                        .arg(&((rows * dim) as i32))
                        .arg(&split_mode)
                        .launch(split_cfg)?;
                }
                Ok((s.clone_dtoh(&y)?, s.clone_dtoh(&z)?))
            };
            let floor: Vec<f32> = gate_host
                .iter()
                .zip(up_host)
                .map(|(g, u)| g.to_f32().abs() * u.to_f32().abs() * 2f32.powi(-23))
                .collect();
            let ref_for = |mode: i32| -> Vec<bf16> {
                gate_host
                    .iter()
                    .zip(up_host)
                    .map(|(g, u)| {
                        let (a, b) = if mode == 3 {
                            (u.to_f32(), g.to_f32())
                        } else {
                            (g.to_f32(), u.to_f32())
                        };
                        let act = a / (1.0 + (-a).exp());
                        bf16::from_f32(if mode == 1 {
                            act * b
                        } else {
                            bf16::from_f32(act).to_f32() * b
                        })
                    })
                    .collect()
            };
            let ref_mode0 = ref_for(0);
            let (fused_out, split_out) = run(2)?;
            for (kernel, out) in [("silu_mul", &fused_out), ("silu_mul_split", &split_out)] {
                let stats = Stats::with_floor(out, reference, Some(&floor))?;
                println!(
                    "GEMMA4_GELU_TANH {}",
                    stats.line(&format!("{kernel}.{key}"))
                );
                defects += usize::from(!(stats.passes() && stats.max_ulp == 0));
            }
            defects += usize::from(Stats::new(&fused_out, &split_out)?.max_ulp != 0);
            for (mode, expected) in [(0, &ref_mode0), (1, &ref_for(1)), (3, &ref_for(3))] {
                let (f_out, s_out) = run(mode)?;
                for (kernel, out) in [("silu_mul", &f_out), ("silu_mul_split", &s_out)] {
                    let stats = Stats::with_floor(out, expected, Some(&floor))?;
                    println!(
                        "SILU_MUL_MODE{mode} {}",
                        stats.line(&format!("{kernel}.{key}"))
                    );
                    defects += usize::from(!(stats.passes() && stats.max_ulp == 0));
                    if mode == 0 {
                        let mutant = Stats::with_floor(out, reference, Some(&floor))?;
                        undetected +=
                            usize::from(!(mutant.is_detected_mutant() && !mutant.passes()));
                    }
                }
                if mode == 3 && Stats::with_floor(&f_out, &ref_mode0, Some(&floor))?.passes() {
                    undetected += 1;
                }
                defects += usize::from(Stats::new(&f_out, &s_out)?.max_ulp != 0);
            }
            cases += 1;
        }
        println!(
            "GEMMA4_GELU_TANH cases={cases} defects={defects} undetected_mutants={undetected}"
        );
        ensure!(defects == 0 && undetected == 0, "GEMMA4_GELU_TANH FAIL");
        let common = CommonOpsRef::new(&device.ctx)?;
        device.finish_upload()?;
        let (mut product_cases, mut product_defects, mut controls) = (0, 0, 0);
        for (rows, heads) in [(17u32, 2u32), (1024, 1)] {
            let pitch = if heads == 1 { 256 } else { 263 };
            let stride = [u64::from(heads) * pitch, pitch, 1];
            let count = rows as usize * stride[0] as usize + 32;
            let xh: Vec<_> = (0..count)
                .map(|i| bf16::from_f32(((i * 37 % 1009) as f32 - 504.0) / 128.0))
                .collect();
            let uh: Vec<_> = (0..count)
                .map(|i| bf16::from_f32(((i * 41 % 1013) as f32 - 506.0) / 256.0))
                .collect();
            let x = s.clone_htod(&xh)?;
            let up = s.clone_htod(&uh)?;
            let sentinel = vec![bf16::from_f32(-32.0); count];
            let raw = s.clone_htod(&sentinel)?;
            let xv = view(&x, s, 16, [rows, heads, 256], stride)?;
            let uv = view(&up, s, 16, [rows, heads, 256], stride)?;
            common.gate.gelu(
                s,
                xv,
                &mut TensorMut(view(&raw, s, 16, [rows, heads, 256], stride)?),
                GeluMode::Tanh,
            )?;
            let raw = s.clone_dtoh(&raw)?;
            let mut expected = sentinel.clone();
            let mut single_round_mismatches = 0;
            for row in 0..rows as usize {
                for head in 0..heads as usize {
                    for d in 0..256 {
                        let i = 16 + row * stride[0] as usize + head * pitch as usize + d;
                        expected[i] = bf16::from_f32(raw[i].to_f32() * uh[i].to_f32());
                        let v = xh[i].to_f32();
                        let inner = 0.797_884_6_f32 * (v + 0.044_715_f32 * (v * v * v));
                        let wrong =
                            bf16::from_f32((0.5 * v) * (1.0 + inner.tanh()) * uh[i].to_f32());
                        single_round_mismatches += usize::from(wrong != expected[i]);
                    }
                }
            }
            controls += usize::from(single_round_mismatches > 0);
            for graph in [false, true] {
                let out = s.clone_htod(&sentinel)?;
                let ov = view(&out, s, 16, [rows, heads, 256], stride)?;
                if graph {
                    let captured = super::super::super::moe::testing::capture(s, || {
                        common.gate.gelu_tanh_mul(s, xv, uv, &mut TensorMut(ov))
                    })?;
                    captured.launch()?;
                    captured.launch()?;
                } else {
                    common.gate.gelu_tanh_mul(s, xv, uv, &mut TensorMut(ov))?;
                }
                let out = s.clone_dtoh(&out)?;
                let mismatches = crate::test_support::bit_diff(&out, &expected);
                println!(
                    "GELU_TANH_MUL rows={rows} heads={heads} graph={graph} bit_mismatches={mismatches} single_round_mismatches={single_round_mismatches}"
                );
                product_cases += 1;
                product_defects += usize::from(mismatches != 0);
            }
        }
        println!(
            "GELU_TANH_MUL_RESULT cases={product_cases} defects={product_defects} single_round_controls={controls}"
        );
        ensure!(
            product_cases == 4 && product_defects == 0 && controls == 2,
            "GELU_TANH_MUL FAIL"
        );
        drop((common, fused, split, module, device));
    }
    let exe = std::env::current_exe()?;
    for case in ["odd_dim", "unaligned", "zero_rows", "bad_mode"] {
        let status = std::process::Command::new(&exe)
            .arg("--exact")
            .arg(
                concat!(
                    module_path!(),
                    "::gelu_tanh_gated_activation_matches_the_definition_gpu"
                )
                .split_once("::")
                .expect("test crate module")
                .1,
            )
            .arg("--include-ignored")
            .arg("--nocapture")
            .env("FF_ACT_TRAP_CHILD", case)
            .status()?;
        ensure!(
            status.code() == Some(3),
            "silu_mul trap child {case} unexpected status {status:?}"
        );
        println!("SILU_MUL_TRAP case={case} trapped=true");
    }
    Ok(())
}

pub(in crate::backend::cuda) fn rms_f32(x: &[f32], weight: &[bf16]) -> Vec<bf16> {
    let mean = x.iter().map(|v| f64::from(v * v)).sum::<f64>() as f32 / x.len() as f32;
    let inv = 1.0 / (mean + 1e-6).sqrt();
    x.iter()
        .zip(weight)
        .map(|(v, w)| bf16::from_f32(v * inv * w.to_f32()))
        .collect()
}

#[test]
#[ignore = "requires a GPU and FF_GEMMA4_FIXTURES"]
fn unrounded_norm_and_branch_boundary_match_the_definition_gpu() -> Result<()> {
    use super::super::super::engine::contracts::RowDomain;
    use super::super::super::engine::contracts::SeqRef;
    use super::super::super::engine::contracts::Tensor;
    use super::super::super::engine::contracts::TensorMut;
    use super::super::super::engine::contracts::view;
    use super::super::super::ops::common::CommonOpsRef;
    use super::super::super::ops::common::RmsMode;
    use super::super::super::ops::common::RmsOptions;
    use crate::backend::gpu::{CudaSlice, CudaStream, DevicePtr};
    use std::sync::Arc;
    fn heads(
        b: &CudaSlice<bf16>,
        s: &Arc<CudaStream>,
        rows: usize,
        h: u32,
        d: u32,
    ) -> Result<Tensor<bf16, 3>> {
        view(
            b,
            s,
            0,
            [u32::try_from(rows)?, h, d],
            [u64::from(h) * u64::from(d), u64::from(d), 1],
        )
    }
    let device = Device::new(0)?;
    let s = &device.stream;
    let common = CommonOpsRef::new(&device.ctx)?;
    let data = fixture("norm.safetensors")?;
    let (mut cases, mut defects, mut undetected) = (0, 0, 0);
    let options = RmsOptions {
        mode: RmsMode::Unrounded,
        eps: 1e-6,
    };

    for (rows, h, d) in [(17usize, 1usize, 256usize), (64, 2, 512)] {
        let meta = s.clone_htod(&[0i32, rows as i32, rows as i32, rows as i32, 1, 0, 0, 0])?;
        let domain = RowDomain {
            meta: SeqRef {
                ptr: meta.device_ptr(s).0,
            },
            row_base: 0,
            row_capacity: rows as u32,
        };
        let key = format!("ns.r{rows}.h{h}.d{d}");
        let x = s.clone_htod(tensor(&data, &format!("{key}.x"))?)?;
        let reference = tensor(&data, &format!("{key}.out"))?;
        let run = |weight: &[bf16]| -> Result<Vec<bf16>> {
            let weight = s.clone_htod(weight)?;
            let y = s.alloc_zeros::<bf16>(rows * h * d)?;
            common.norm.rms_with(
                s,
                domain,
                heads(&x, s, rows, h as u32, d as u32)?,
                view(&weight, s, 0, [u32::try_from(weight.len())?], [1])?,
                &mut TensorMut(heads(&y, s, rows, h as u32, d as u32)?),
                options,
            )?;
            s.clone_dtoh(&y).context("Gemma device readback failed")
        };
        let stats = Stats::new(&run(&vec![bf16::ONE; d])?, reference)?;
        println!("GEMMA4_V_NORM {}", stats.line(&key));
        defects += usize::from(!stats.passes());
        let stats = Stats::new(&run(tensor(&data, &format!("kw{d}"))?)?, reference)?;
        println!("GEMMA4_V_NORM_MUTANT scaled {}", stats.line(&key));
        undetected += usize::from(!(stats.is_detected_mutant() && !stats.passes()));
        cases += 1;
    }

    let module = cubin::module(&device.ctx, "q38_common")?;
    let branch = module.load_function("rms_branch_add")?;
    for (tag, rows) in [("e2b", 17usize), ("e4b", 64)] {
        let weight = |name: &str| tensor(&data, &format!("br.{tag}.{name}"));
        let hidden = weight("w_post_attn")?.len();
        let scalar = s.clone_htod(weight("scalar")?)?;
        let key = format!("br.{tag}.r{rows}");
        let (xh, bh) = (
            tensor(&data, &format!("{key}.x"))?,
            tensor(&data, &format!("{key}.b"))?,
        );
        let b = s.clone_htod(bh)?;
        for (label, w_branch, w_norm, with_scalar, out_key, n_key) in [
            (
                "post_attention",
                "w_post_attn",
                "w_pre_ff",
                false,
                "out_a",
                "n_a",
            ),
            ("layer_end", "w_post_ff", "w_next", true, "out_b", "n_b"),
        ] {
            let w_norm_host = weight(w_norm)?;
            let (w_branch, w_norm) = (s.clone_htod(weight(w_branch)?)?, s.clone_htod(w_norm_host)?);
            let expected_x = tensor(&data, &format!("{key}.{out_key}"))?;
            let expected_n = tensor(&data, &format!("{key}.{n_key}"))?;
            let run = |use_scalar: bool| -> Result<(Vec<bf16>, Vec<bf16>)> {
                let mut x = s.clone_htod(xh)?;
                let mut n = s.alloc_zeros::<bf16>(rows * hidden)?;
                let null = 0u64;
                unsafe {
                    let mut launch = s.launch_builder(&branch);
                    launch.arg(&mut x).arg(&b).arg(&w_branch);
                    if use_scalar {
                        launch.arg(&scalar);
                    } else {
                        launch.arg(&null);
                    }
                    launch
                        .arg(&w_norm)
                        .arg(&mut n)
                        .arg(&(hidden as u32))
                        .arg(&1e-6f32)
                        .launch(super::super::super::ops::common::grid(rows, 256))?;
                }
                Ok((s.clone_dtoh(&x)?, s.clone_dtoh(&n)?))
            };
            let (got_x, got_n) = run(with_scalar)?;
            let scale = if with_scalar {
                weight("scalar")?[0].to_f32().abs()
            } else {
                1.0
            };
            let floor_x: Vec<f32> = xh
                .iter()
                .map(|v| 2.0 * scale * bf16_ulp(v.to_f32()))
                .collect();
            let floor_n: Vec<f32> = expected_x
                .chunks(hidden)
                .zip(floor_x.chunks(hidden))
                .zip(expected_n.chunks(hidden))
                .flat_map(|((row, fx), n_ref)| {
                    let mean =
                        row.iter().map(|v| v.to_f32() * v.to_f32()).sum::<f32>() / hidden as f32;
                    let inv = 1.0 / (mean + 1e-6).sqrt();
                    row.iter()
                        .enumerate()
                        .map(|(i, _)| {
                            inv * w_norm_host[i].to_f32().abs() * fx[i]
                                + bf16_ulp(n_ref[i].to_f32())
                        })
                        .collect::<Vec<_>>()
                })
                .collect();
            for (name, got, reference, floor) in [
                ("x", &got_x, expected_x, &floor_x),
                ("n", &got_n, expected_n, &floor_n),
            ] {
                let stats = Stats::with_floor(got, reference, Some(floor))?;
                println!(
                    "GEMMA4_BRANCH_NORM {}",
                    stats.line(&format!("{key}.{label}.{name}"))
                );
                defects += usize::from(!stats.passes());
            }
            if with_scalar {
                let (got_x, _) = run(false)?;
                let stats = Stats::new(&got_x, expected_x)?;
                undetected += usize::from(!(stats.is_detected_mutant() && !stats.passes()));
            }
            let summed: Vec<bf16> = xh
                .iter()
                .zip(bh)
                .map(|(a, b)| bf16::from_f32(a.to_f32() + b.to_f32()))
                .collect();
            let w = weight(if with_scalar {
                "w_post_ff"
            } else {
                "w_post_attn"
            })?;
            let llama: Vec<bf16> = summed
                .chunks(hidden)
                .flat_map(|row| rms_f32(&row.iter().map(|v| v.to_f32()).collect::<Vec<_>>(), w))
                .collect();
            let stats = Stats::new(&llama, expected_x)?;
            undetected += usize::from(!(stats.is_detected_mutant() && !stats.passes()));
        }
        cases += 1;
    }
    for (hidden, rows) in [(1536usize, 17usize), (2560, 1024)] {
        let values = |period: usize, count: usize| {
            (0..count)
                .map(|i| bf16::from_f32(((i * 37 + 11) % period) as f32 / 256.0 - 1.0))
                .collect::<Vec<_>>()
        };
        let mut x = s.clone_htod(&values(1009, rows * hidden))?;
        let b = s.clone_htod(&values(1013, rows * hidden))?;
        let wb = s.clone_htod(&values(509, hidden))?;
        let wn = s.clone_htod(&values(503, hidden))?;
        let scalar = s.clone_htod(&[bf16::from_f32(0.875)])?;
        let mut reused = s.alloc_zeros::<bf16>(rows * hidden)?;
        unsafe {
            s.launch_builder(&branch)
                .arg(&mut x)
                .arg(&b)
                .arg(&wb)
                .arg(&scalar)
                .arg(&wn)
                .arg(&mut reused)
                .arg(&(hidden as u32))
                .arg(&1e-6f32)
                .launch(super::super::super::ops::common::grid(rows, 256))?;
        }
        let meta = s.clone_htod(&[0i32, rows as i32, rows as i32, rows as i32, 1, 0, 0, 0])?;
        let domain = RowDomain {
            meta: SeqRef {
                ptr: meta.device_ptr(s).0,
            },
            row_base: 0,
            row_capacity: rows as u32,
        };
        let normalize = |weight: &CudaSlice<bf16>| -> Result<Vec<bf16>> {
            let output = s.alloc_zeros::<bf16>(rows * hidden)?;
            common.norm.rms_with(
                s,
                domain,
                heads(&x, s, rows, 1, hidden as u32)?,
                view(weight, s, 0, [u32::try_from(weight.len())?], [1])?,
                &mut TensorMut(heads(&output, s, rows, 1, hidden as u32)?),
                options,
            )?;
            s.clone_dtoh(&output).context("norm reuse readback failed")
        };
        let actual = s.clone_dtoh(&reused)?;
        let mismatches = crate::test_support::bit_diff(&actual, &normalize(&wn)?);
        let control = crate::test_support::bit_diff(&actual, &normalize(&wb)?);
        ensure!(mismatches == 0 && control > 0, "norm reuse/control differs");
        println!(
            "NORM_REUSE PASS rows={rows} hidden={hidden} bit_mismatches={mismatches} wrong_weight_mismatches={control}"
        );
    }
    println!("GEMMA4_NORM cases={cases} defects={defects} undetected_mutants={undetected}");
    ensure!(defects == 0 && undetected == 0, "GEMMA4_NORM FAIL");
    Ok(())
}

fn rope_positions() -> Vec<u32> {
    [0u32, 1, 511, 512, 513, 1023, 1024, 131071]
        .into_iter()
        .chain((0..56u32).map(|i| (i * 997 + 13) % 131072))
        .collect()
}

#[test]
#[ignore = "requires a GPU and FF_GEMMA4_FIXTURES"]
fn proportional_and_default_rope_tables_match_the_definition_gpu() -> Result<()> {
    use crate::model_spec::RopeSpec;
    const CAPACITY: usize = 131072;
    let device = Device::new(0)?;
    let s = &device.stream;
    let rope = cubin::module(&device.ctx, "rope")?.load_function("rope_table_kv")?;
    let data = fixture("rope.safetensors")?;
    let positions = rope_positions();
    let positions_device =
        s.clone_htod(&positions.iter().map(|&p| p as i32).collect::<Vec<_>>())?;
    let dummy = s.alloc_zeros::<bf16>(16)?;
    let sliding = RopeSpec {
        theta: 10000.0,
        pairs: 128,
        pair_stride: 128,
        denominator: 256,
    };
    let full = RopeSpec {
        theta: 1000000.0,
        pairs: 64,
        pair_stride: 256,
        denominator: 512,
    };
    let (mut cases, mut defects, mut undetected) = (0, 0, 0);
    for (tag, d, spec) in [("sliding", 256usize, sliding), ("full", 512usize, full)] {
        let half = d / 2;
        let table = spec.table(d as u32, CAPACITY)?;
        // |angle error| <= p * inv_i * 2^-24 (inverse frequency) + p * inv_i * 2^-24 (product), both F32 roundings.
        let cs_floor: Vec<f32> = positions
            .iter()
            .flat_map(|&p| {
                (0..half).map(move |i| {
                    if (i as u32) < spec.pairs {
                        let inv = 1.0 / spec.theta.powf((2 * i) as f32 / spec.denominator as f32);
                        p as f32 * inv * 2f32.powi(-23)
                    } else {
                        0.0
                    }
                })
            })
            .collect();
        for (name, reference) in [("cos", 0usize), ("sin", half)] {
            let want = tensor(&data, &format!("rope.{tag}.{name}"))?;
            let got: Vec<bf16> = positions
                .iter()
                .flat_map(|&p| {
                    table[p as usize * d + reference..p as usize * d + reference + half]
                        .iter()
                        .copied()
                })
                .collect();
            let want_half: Vec<bf16> = want
                .chunks(d)
                .flat_map(|row| row[..half].iter().copied())
                .collect();
            let stats = Stats::with_floor(&got, &want_half, Some(&cs_floor))?;
            println!("GEMMA4_ROPE_TABLE {}", stats.line(&format!("{tag}.{name}")));
            defects += usize::from(!stats.passes());
        }
        let upload = |table: &[bf16]| {
            let paired: Vec<_> = table
                .chunks_exact(d)
                .flat_map(|row| row.iter().chain(row).copied())
                .collect();
            s.clone_htod(&paired)
        };
        let table_device = upload(&table)?;
        let run = |table: &crate::backend::gpu::CudaSlice<bf16>,
                   x: &[bf16],
                   heads: usize|
         -> Result<Vec<bf16>> {
            let mut x = s.clone_htod(x)?;
            for row in 0..positions.len() {
                let mut view = x.slice_mut(row * heads * d..(row + 1) * heads * d);
                let start = positions_device.slice(row..row + 1);
                unsafe {
                    s.launch_builder(&rope)
                        .arg(&mut view)
                        .arg(&dummy)
                        .arg(&dummy)
                        .arg(table)
                        .arg(&start)
                        .arg(&1i32)
                        .arg(&(heads as i32))
                        .arg(&0i32)
                        .arg(&(d as i32))
                        .arg(&(CAPACITY as i32))
                        .arg(&((heads * d) as i32))
                        .launch(flat(heads * half))?;
                }
            }
            s.clone_dtoh(&x).context("Gemma device readback failed")
        };
        let mutants: Vec<(&str, crate::backend::gpu::CudaSlice<bf16>)> = if tag == "full" {
            [
                ("rotate_all_256", RopeSpec { pairs: 256, ..spec }),
                (
                    "denominator_256",
                    RopeSpec {
                        denominator: 256,
                        ..spec
                    },
                ),
            ]
            .into_iter()
            .map(|(name, mutant)| Ok((name, upload(&mutant.table(d as u32, CAPACITY)?)?)))
            .collect::<Result<_>>()?
        } else {
            Vec::new()
        };
        for heads in [1usize, 8] {
            let key = format!("rope.{tag}.h{heads}");
            let x = tensor(&data, &format!("{key}.x"))?;
            let reference = tensor(&data, &format!("{key}.out"))?;
            let cos_ref = tensor(&data, &format!("rope.{tag}.cos"))?;
            let sin_ref = tensor(&data, &format!("rope.{tag}.sin"))?;
            // F_out = a*(F_cs+U(c)) + b*(F_cs+U(s)) + U(a|c|) + U(b|s|) + U(|out_ref|).
            let out_floor: Vec<f32> = (0..positions.len() * heads * d)
                .map(|e| {
                    let (row, lane) = (e / (heads * d), e % d);
                    let i = lane % half;
                    let base = e - lane;
                    let (a, b) = (
                        x[base + i].to_f32().abs(),
                        x[base + half + i].to_f32().abs(),
                    );
                    let (c, sn) = (cos_ref[row * d + i].to_f32(), sin_ref[row * d + i].to_f32());
                    let (fc, fs) = (
                        cs_floor[row * half + i] + bf16_ulp(c),
                        cs_floor[row * half + i] + bf16_ulp(sn),
                    );
                    let (cos_operand, sin_operand) = if lane < half { (a, b) } else { (b, a) };
                    cos_operand * fc
                        + sin_operand * fs
                        + bf16_ulp(cos_operand * c.abs())
                        + bf16_ulp(sin_operand * sn.abs())
                        + bf16_ulp(reference[e].to_f32())
                })
                .collect();
            let stats =
                Stats::with_floor(&run(&table_device, x, heads)?, reference, Some(&out_floor))?;
            println!("GEMMA4_ROPE {}", stats.line(&key));
            defects += usize::from(!stats.passes());
            for (name, mutant) in &mutants {
                let stats = Stats::new(&run(mutant, x, heads)?, reference)?;
                println!("GEMMA4_ROPE_MUTANT {name} {}", stats.line(&key));
                undetected += usize::from(!(stats.is_detected_mutant() && !stats.passes()));
            }
            if tag == "full" {
                let mut stride = x.to_vec();
                for (r, &p) in positions.iter().enumerate() {
                    for h in 0..heads {
                        let base = (r * heads + h) * d;
                        for i in 0..64usize {
                            let row = p as usize * d;
                            let (c, sn) = (table[row + i].to_f32(), table[row + half + i].to_f32());
                            let (a, b) = (x[base + i].to_f32(), x[base + 64 + i].to_f32());
                            stride[base + i] = bf16::from_f32(a * c - b * sn);
                            stride[base + 64 + i] = bf16::from_f32(b * c + a * sn);
                        }
                    }
                }
                let stats = Stats::new(&stride, reference)?;
                println!("GEMMA4_ROPE_MUTANT pair_stride_64 {}", stats.line(&key));
                undetected += usize::from(!(stats.is_detected_mutant() && !stats.passes()));
            }
            cases += 1;
        }
    }
    println!("GEMMA4_ROPE cases={cases} defects={defects} undetected_mutants={undetected}");
    ensure!(defects == 0 && undetected == 0, "GEMMA4_ROPE FAIL");
    Ok(())
}
