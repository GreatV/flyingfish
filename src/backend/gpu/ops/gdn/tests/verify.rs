use super::*;

#[cfg(feature = "cuda")]
fn gate_projection_rows(
    device: &crate::backend::gpu::Device,
    shape: [u32; 2],
    weights: [Vec<bf16>; 4],
    hidden: &[bf16],
) -> Result<usize> {
    use crate::backend::gpu::calibrate::closure::Closure;
    use crate::backend::gpu::ops::blas::Blas;
    use crate::backend::gpu::ops::common::Ops;
    use crate::backend::gpu::ops::linear::LayerLinearPlan;
    use crate::backend::gpu::weights::StoredTensor;
    use crate::backend::gpu::weights::WeightCatalog;
    use crate::format::checkpoint::TensorEntry;
    use crate::format::checkpoint::TensorManifest;
    use crate::format::checkpoint::TensorScope;
    let [heads, width] = shape;
    let rows = crate::plan::linear::MAX_SKINNY_ROWS;
    ensure!(hidden.len() == width as usize, "gate input extent");
    let stream = &device.stream;
    let mut entries = std::collections::BTreeMap::new();
    let mut tensors = std::collections::BTreeMap::new();
    let mut bytes = 0;
    for (role, weight) in ["in_proj_a.weight", "in_proj_b.weight", "A_log", "dt_bias"]
        .into_iter()
        .zip(weights)
    {
        let name = format!("model.language_model.layers.0.linear_attn.{role}");
        let shape = if role.ends_with(".weight") {
            vec![heads as usize, width as usize]
        } else {
            vec![heads as usize]
        };
        ensure!(
            weight.len() == shape.iter().product::<usize>(),
            "gate weight extent"
        );
        let size = weight.len() * size_of::<bf16>();
        entries.insert(
            name.clone(),
            TensorEntry {
                dtype: safetensors::Dtype::BF16,
                shape,
                shard: "gate-projection.safetensors".into(),
                bytes: size,
                load: true,
                data_start: 0,
                data_offsets: [0, size as u64],
                scope: TensorScope::Text,
                layer: Some(0),
                role: format!("linear_attn.{role}"),
                scale_name: None,
                quant: None,
                swap_halves: false,
            },
        );
        tensors.insert(name, StoredTensor::Bf16(stream.clone_htod(&weight)?));
        bytes += size;
    }
    let catalog = WeightCatalog {
        #[cfg(feature = "cuda")]
        dense: None,
        linear_format: crate::model_spec::LinearFormat::Bf16,
        tensors,
        manifest: TensorManifest {
            entries,
            resident_bytes: bytes,
        },
        bytes,
        upload_content_sha256: None,
        upload_hashed_bytes: None,
        load_wall_ms: 0.0,
        classic: None,
    };
    let dequant = crate::plan::linear::LayerDequantPlan::from_manifest(
        &catalog.manifest,
        0,
        catalog.linear_format,
    )?;
    let layer = LayerLinearPlan::bind(&dequant, &catalog, None, stream)?;
    let runtime = std::path::PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?);
    let ops = Ops::new(&device.ctx)?;
    let blas = Blas::new(
        device,
        &ops,
        &runtime,
        std::rc::Rc::new(Closure::new(false, "gate projection invariance".into())),
    )?;
    for m in 1..=rows as u32 {
        layer.prepare(&blas, m)?;
    }
    let gate = cubin::module(&device.ctx, "q38_common")?.load_function(match heads {
        48 => "q38_gdn_gates",
        32 => "gdn_gates_h32",
        _ => anyhow::bail!("unsupported published gate heads={heads}"),
    })?;
    let a_log = catalog.bf16("model.language_model.layers.0.linear_attn.A_log")?;
    let dt = catalog.bf16("model.language_model.layers.0.linear_attn.dt_bias")?;
    let mut defects = 0;
    for distinct in [false, true] {
        let values: Vec<_> = (0..rows * width as usize)
            .map(|i| {
                let row = i / width as usize;
                let col = i % width as usize;
                if distinct {
                    bf16::from_f32(
                        hidden[col].to_f32()
                            + (((row * 73 + col * 31) % 509) as f32 - 254.0) / 512.0,
                    )
                } else {
                    hidden[col]
                }
            })
            .collect();
        let input = stream.clone_htod(&values)?;
        let reference: Vec<_> = (0..3)
            .map(|_| stream.alloc_zeros::<bf16>(rows * heads as usize))
            .collect::<std::result::Result<_, _>>()?;
        let reference_g = stream.alloc_zeros::<f32>(rows * heads as usize)?;
        let reference_beta_fp32 = stream.alloc_zeros::<f32>(rows * heads as usize)?;
        let mut a = stream.alloc_zeros::<bf16>((rows + 1) * heads as usize)?;
        let mut b = stream.alloc_zeros::<bf16>((rows + 1) * heads as usize)?;
        let mut beta = stream.alloc_zeros::<bf16>((rows + 1) * heads as usize)?;
        let mut beta_fp32 = stream.alloc_zeros::<f32>((rows + 1) * heads as usize)?;
        let mut g = stream.alloc_zeros::<f32>((rows + 1) * heads as usize)?;
        for row in 0..rows {
            for (role, output) in ["a", "b"].into_iter().zip(&reference) {
                layer.run(
                    &blas,
                    &format!("linear_attn.in_proj_{role}.weight"),
                    ExecutionPhase::Decode,
                    geometry_view(
                        &input,
                        stream,
                        [1, width],
                        [u64::from(width), 1],
                        row * width as usize,
                    )?,
                    &mut TensorMut(geometry_view(
                        output,
                        stream,
                        [1, heads],
                        [u64::from(heads), 1],
                        row * heads as usize,
                    )?),
                )?;
            }
        }
        let reference_meta = geometry_meta(stream, 67, rows as u32)?;
        crate::backend::gpu::ops::common::GateOps::gdn_gates_with(
            &gate,
            stream,
            RowDomain {
                meta: SeqRef {
                    ptr: reference_meta.device_ptr(stream).0,
                },
                row_base: 0,
                row_capacity: rows as u32,
            },
            GdnGateBindings {
                a: geometry_view(
                    &reference[0],
                    stream,
                    [rows as u32, heads],
                    [u64::from(heads), 1],
                    0,
                )?,
                b: geometry_view(
                    &reference[1],
                    stream,
                    [rows as u32, heads],
                    [u64::from(heads), 1],
                    0,
                )?,
                a_log: geometry_view(a_log, stream, [heads], [1], 0)?,
                dt_bias: geometry_view(dt, stream, [heads], [1], 0)?,
                beta: &mut TensorMut(geometry_view(
                    &reference[2],
                    stream,
                    [rows as u32, heads],
                    [u64::from(heads), 1],
                    0,
                )?),
                beta_fp32: &mut TensorMut(geometry_view(
                    &reference_beta_fp32,
                    stream,
                    [rows as u32, heads],
                    [u64::from(heads), 1],
                    0,
                )?),
                g: &mut TensorMut(geometry_view(
                    &reference_g,
                    stream,
                    [rows as u32, heads],
                    [u64::from(heads), 1],
                    0,
                )?),
            },
        )?;
        let expected: Vec<_> = reference
            .iter()
            .map(|value| stream.clone_dtoh(value))
            .collect::<std::result::Result<_, _>>()?;
        let expected_g = stream.clone_dtoh(&reference_g)?;
        let expected_beta_fp32 = stream.clone_dtoh(&reference_beta_fp32)?;
        for m in [2u32, 5, rows as u32] {
            let meta = geometry_meta(stream, 67, m)?;
            for graph in [false, true] {
                let canary = bf16::from_bits(0x7fc1);
                for output in [&mut a, &mut b, &mut beta] {
                    stream.memcpy_htod(&vec![canary; output.len()], &mut output.slice_mut(..))?;
                }
                stream.memcpy_htod(
                    &vec![f32::from_bits(0x7fc00001); g.len()],
                    &mut g.slice_mut(..),
                )?;
                stream.memcpy_htod(
                    &vec![f32::from_bits(0x7fc00001); beta_fp32.len()],
                    &mut beta_fp32.slice_mut(..),
                )?;
                device.finish_upload()?;
                let execute = || -> Result<()> {
                    for (role, output) in [("a", &a), ("b", &b)] {
                        layer.run(
                            &blas,
                            &format!("linear_attn.in_proj_{role}.weight"),
                            ExecutionPhase::Prefill,
                            geometry_view(&input, stream, [m, width], [u64::from(width), 1], 0)?,
                            &mut TensorMut(geometry_view(
                                output,
                                stream,
                                [m, heads],
                                [u64::from(heads), 1],
                                0,
                            )?),
                        )?;
                    }
                    crate::backend::gpu::ops::common::GateOps::gdn_gates_with(
                        &gate,
                        stream,
                        RowDomain {
                            meta: SeqRef {
                                ptr: meta.device_ptr(stream).0,
                            },
                            row_base: 0,
                            row_capacity: m,
                        },
                        GdnGateBindings {
                            a: geometry_view(&a, stream, [m, heads], [u64::from(heads), 1], 0)?,
                            b: geometry_view(&b, stream, [m, heads], [u64::from(heads), 1], 0)?,
                            a_log: geometry_view(a_log, stream, [heads], [1], 0)?,
                            dt_bias: geometry_view(dt, stream, [heads], [1], 0)?,
                            beta: &mut TensorMut(geometry_view(
                                &beta,
                                stream,
                                [m, heads],
                                [u64::from(heads), 1],
                                0,
                            )?),
                            beta_fp32: &mut TensorMut(geometry_view(
                                &beta_fp32,
                                stream,
                                [m, heads],
                                [u64::from(heads), 1],
                                0,
                            )?),
                            g: &mut TensorMut(geometry_view(
                                &g,
                                stream,
                                [m, heads],
                                [u64::from(heads), 1],
                                0,
                            )?),
                        },
                    )
                };
                if graph {
                    crate::backend::gpu::testing::capture(stream, execute)?.launch()?;
                } else {
                    execute()?;
                }
                let got: Vec<_> = [&a, &b, &beta]
                    .into_iter()
                    .map(|value| stream.clone_dtoh(value))
                    .collect::<std::result::Result<_, _>>()?;
                let got_g = stream.clone_dtoh(&g)?;
                let got_beta_fp32 = stream.clone_dtoh(&beta_fp32)?;
                let count = m as usize * heads as usize;
                ensure!(
                    got.iter()
                        .all(|values| values[..count].iter().all(|v| v.is_finite()))
                        && got_g[..count].iter().all(|v| v.is_finite())
                        && got_beta_fp32[..count].iter().all(|v| v.is_finite()),
                    "Runner FAIL nonfinite gate projection"
                );
                ensure!(
                    got.iter().all(|values| values[count..]
                        .iter()
                        .all(|v| v.to_bits() == canary.to_bits()))
                        && got_g[count..].iter().all(|v| v.to_bits() == 0x7fc00001)
                        && got_beta_fp32[count..]
                            .iter()
                            .all(|v| v.to_bits() == 0x7fc00001),
                    "gate projection wrote a dead row"
                );
                let mut mismatch_counts = Vec::new();
                for (role, (actual, expected)) in ["a", "b", "beta"]
                    .into_iter()
                    .zip(got.iter().zip(&expected))
                {
                    let mismatches: Vec<_> = actual[..count].iter().zip(expected).enumerate()
                            .filter(|(_, (a,b))| a.to_bits() != b.to_bits())
                            .map(|(index, (a,b))| serde_json::json!({"row":index / heads as usize,"head":index % heads as usize,"actual":a.to_f32(),"expected":b.to_f32()})).collect();
                    mismatch_counts.push(mismatches.len());
                    if !mismatches.is_empty() {
                        println!(
                            "DEFECT GDN_GATE_PROJECTION_VALUES {}",
                            serde_json::json!({"weight":shape,"distinct":distinct,"rows":m,"graph":graph,"role":role,"mismatches":mismatches})
                        );
                    }
                }
                mismatch_counts.push(
                    got_g[..count]
                        .iter()
                        .zip(&expected_g)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count(),
                );
                mismatch_counts.push(
                    got_beta_fp32[..count]
                        .iter()
                        .zip(&expected_beta_fp32)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count(),
                );
                let exact = mismatch_counts.iter().all(|n| *n == 0);
                defects += usize::from(!exact);
                println!(
                    "{} GDN_GATE_PROJECTION {}",
                    if exact { "PASS" } else { "DEFECT" },
                    serde_json::json!({"weight":shape,"distinct":distinct,"rows":m,"graph":graph,"compared_per_output":count,"mismatches_a_b_beta_beta_fp32_g":mismatch_counts})
                );
                if heads == 48 && !distinct && m == 5 && !graph {
                    let index = heads as usize + 43;
                    println!(
                        "GDN_GATE_HEAD43 {}",
                        serde_json::json!({"head":43,"row":1,"weight":shape,
                            "a_m1":expected[0][index].to_f32(),"a_m5":got[0][index].to_f32(),
                            "b_m1":expected[1][index].to_f32(),"b_m5":got[1][index].to_f32(),
                            "beta_m1":expected[2][index].to_f32(),"beta_m5":got[2][index].to_f32()})
                    );
                }
            }
        }
    }
    println!(
        "GDN_GATE_PROJECTION_BINDING {}",
        serde_json::json!({"weight":shape,"fixed_lt_plans":blas.fixed_plan_count()})
    );
    Ok(defects)
}

#[cfg(feature = "cuda")]
fn gate_projection_isolation(device: &crate::backend::gpu::Device) -> Result<usize> {
    use safetensors::{Dtype, SafeTensors};
    let model = std::path::PathBuf::from(std::env::var("FF_Q38_MODEL")?);
    let root = std::path::PathBuf::from(std::env::var("FF_Q38_PROBE_DIR")?);
    let spec = crate::model_spec::ModelSpec::read(&model)?;
    let gdn = GdnSpec::from_model(&spec)?;
    ensure!(
        spec.hidden == 5120 && (gdn.hk, gdn.hv, gdn.dk, gdn.dv) == (16, 48, 128, 128),
        "gate isolation requires the published Qwen geometry"
    );
    let mapped = crate::format::checkpoint::MappedCheckpoint::open(&model)?;
    mapped.typed_headers()?;
    let read = |role: &str, shape: &[usize]| -> Result<Vec<bf16>> {
        let name = format!("model.language_model.layers.0.linear_attn.{role}");
        let shard = mapped
            .index
            .weight_map
            .get(&name)
            .context("gate weight missing")?;
        let tensor = mapped.tensor_in_shard(shard, &name)?;
        ensure!(
            tensor.dtype() == Dtype::BF16 && tensor.shape() == shape,
            "gate weight layout {name}"
        );
        Ok(tensor
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|v| bf16::from_bits(u16::from_le_bytes(*v)))
            .collect())
    };
    let trace_bytes = std::fs::read(root.join("scalar-stages.safetensors"))?;
    let trace = SafeTensors::deserialize(&trace_bytes)?;
    let hidden = trace.tensor("target.0.debug.norm1")?;
    ensure!(
        hidden.dtype() == Dtype::F32 && hidden.shape() == [1, 1, 5120],
        "layer0 norm1 trace layout"
    );
    let hidden = hidden
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| {
            let value = f32::from_le_bytes(*v);
            let rounded = bf16::from_f32(value);
            ensure!(
                value.is_finite() && rounded.to_f32().to_bits() == value.to_bits(),
                "trace is not an exact native BF16 widen"
            );
            Ok(rounded)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut defects = gate_projection_rows(
        device,
        [gdn.hv, spec.hidden],
        [
            read("in_proj_a.weight", &[48, 5120])?,
            read("in_proj_b.weight", &[48, 5120])?,
            read("A_log", &[48])?,
            read("dt_bias", &[48])?,
        ],
        &hidden,
    )?;
    let mini = crate::model_spec::ModelSpec::read(&root.join("minicpm"))?;
    let gdn = GdnSpec::from_model(&mini)?;
    ensure!(
        mini.hidden == 2048 && gdn.hv == 32,
        "MiniCPM gate production geometry"
    );
    let matrix = |seed: usize| {
        (0..gdn.hv as usize * mini.hidden as usize)
            .map(|i| {
                bf16::from_f32(
                    (((i / mini.hidden as usize) * 73 + i % mini.hidden as usize * 31 + seed) % 509)
                        as f32
                        / 512.0
                        - 254.0 / 512.0,
                )
            })
            .collect()
    };
    let hidden: Vec<_> = (0..mini.hidden)
        .map(|i| bf16::from_f32((i * 37 % 509) as f32 / 512.0 - 254.0 / 512.0))
        .collect();
    defects += gate_projection_rows(
        device,
        [gdn.hv, mini.hidden],
        [
            matrix(17),
            matrix(191),
            vec![bf16::from_f32(-1.0); gdn.hv as usize],
            vec![bf16::from_f32(0.25); gdn.hv as usize],
        ],
        &hidden,
    )?;
    println!(
        "{} GDN_GATE_PROJECTION_SUMMARY shapes=2 patterns=2 rows=2..16 eager_graph=true defects={defects}",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    Ok(defects)
}

#[test]
#[ignore = "exclusive CUDA, published Qwen gate weights and saved layer0 normalized row"]
#[cfg(feature = "cuda")]
fn gdn_verify_snapshot_rows_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = crate::backend::gpu::Device::new(0)?;
    let projection_defects = gate_projection_isolation(&device)?;
    ensure!(
        projection_defects == 0,
        "DEFECT GDN gate projection cells={projection_defects}"
    );
    Ok(())
}

fn valid_bindings(rows: u32) -> GdnBindings {
    let qwen = GdnSpec::q38();
    let qwen_conv_dim = qwen.conv_dim().expect("Qwen GDN geometry");
    let cd = qwen_conv_dim;
    let bf = size_of::<bf16>() as u64;
    let f32b = size_of::<f32>() as u64;
    let r = u64::from(rows);
    let head = u64::from(qwen.hv);
    let d = u64::from(DV);
    let dk = u64::from(DK);
    // Span headroom so a widened stride fails the stride check, not extent validation.
    let padded = |bytes: u64| bytes + 1024 * 1024;
    unsafe {
        GdnBindings {
            qkv: Tensor::new(
                0x1000,
                [rows, cd],
                [u64::from(cd), 1],
                padded(r * u64::from(cd) * bf),
            )
            .expect("qkv"),
            a: GdnGateInput::PerHead(
                Tensor::new(0x1000, [rows, qwen.hv], [head, 1], padded(r * head * bf)).expect("a"),
            ),
            b: Tensor::new(0x1000, [rows, qwen.hv], [head, 1], padded(r * head * bf)).expect("b"),
            conv_weight: GdnConvWeights::Fused(
                Tensor::new(0x1000, [cd, 4], [4, 1], padded(u64::from(cd) * 4 * bf))
                    .expect("conv_weight"),
            ),
            decay: GdnDecayWeights::Bf16 {
                a_log: Tensor::new(0x1000, [qwen.hv], [1], padded(head * bf)).expect("a_log"),
                dt_bias: Tensor::new(0x1000, [qwen.hv], [1], padded(head * bf)).expect("dt_bias"),
            },
            core_out: TensorMut::new(
                0x1000,
                [rows, qwen.hv, DV],
                [head * d, d, 1],
                padded(r * head * d * bf),
            )
            .expect("core_out"),
            s: TensorMut::new(
                0x1000,
                [qwen.hv, DK, DV],
                [dk * d, d, 1],
                padded(head * dk * d * f32b),
            )
            .expect("s"),
            history: TensorMut::new(0x1000, [cd, 3], [3, 1], padded(u64::from(cd) * 3 * f32b))
                .expect("history"),
        }
    }
}

/// A binding wider than the strides the cores bake in must be rejected by the binding
/// guard, not by extent validation.
#[test]
fn bindings_must_carry_the_kernel_strides() {
    let qwen = GdnSpec::q38();
    let qwen_conv_dim = qwen.conv_dim().expect("Qwen GDN geometry");
    let rows = 4u32;
    check_bindings(&valid_bindings(rows), rows, qwen_conv_dim, qwen.hv)
        .expect("dense bindings must pass");
    let reject = |name: &str, mangle: &dyn Fn(&mut GdnBindings)| {
        let mut b = valid_bindings(rows);
        mangle(&mut b);
        let error = check_bindings(&b, rows, qwen_conv_dim, qwen.hv)
            .expect_err("{name} binding must be rejected");
        assert!(
            error.to_string().contains("GDN"),
            "{name}: expected the binding stride guard, got {error:?}"
        );
    };
    reject("qkv row stride", &|b: &mut GdnBindings| {
        b.qkv.stride[0] += 1
    });
    reject("core_out row stride", &|b: &mut GdnBindings| {
        b.core_out.0.stride[0] += 1
    });
    reject("core_out head stride", &|b: &mut GdnBindings| {
        b.core_out.0.stride[1] += 1
    });
    reject("S head stride", &|b: &mut GdnBindings| b.s.0.stride[0] += 1);
    reject("S key stride", &|b: &mut GdnBindings| b.s.0.stride[1] += 1);
    reject("history channel stride", &|b: &mut GdnBindings| {
        b.history.0.stride[0] += 1
    });
    let cd = u64::from(qwen_conv_dim);
    let el = size_of::<bf16>() as u64;
    let v_off = 2 * u64::from(qwen.hk * DK) * el;
    let v_off_bug = u64::from(qwen.hv * DV) * el + u64::from(qwen.hk * DK) * el;
    for rows in [1u32, 64] {
        let span = cd * el * u64::from(rows);
        let window = as3(0x1000, rows, qwen.hv, qwen_conv_dim, span, v_off).expect("V window");
        assert_eq!(window.shape, [rows, qwen.hv, DV]);
        assert_eq!(window.stride, [cd, u64::from(DV), 1]);
        assert!(as3(0x1000, rows, qwen.hv, qwen_conv_dim, span, v_off_bug).is_err());
    }
}
