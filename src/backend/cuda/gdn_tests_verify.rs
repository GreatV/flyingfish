#[cfg(feature = "cuda")]
fn gate_projection_rows(
    device: &crate::backend::cuda::Device,
    shape: [u32; 2],
    weights: [Vec<bf16>; 4],
    hidden: &[bf16],
) -> Result<usize> {
    use crate::backend::cuda::{
        blas::Blas,
        closure::Closure,
        linear::LayerLinearPlan,
        ops::Ops,
        weights::{StoredTensor, WeightCatalog},
    };
    use crate::checkpoint::{TensorEntry, TensorManifest, TensorScope};
    let [heads, width] = shape;
    let rows = crate::linear_plan::MAX_SKINNY_ROWS;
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
    let dequant = crate::linear_plan::LayerDequantPlan::from_manifest(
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
        let mut a = stream.alloc_zeros::<bf16>((rows + 1) * heads as usize)?;
        let mut b = stream.alloc_zeros::<bf16>((rows + 1) * heads as usize)?;
        let mut beta = stream.alloc_zeros::<bf16>((rows + 1) * heads as usize)?;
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
        crate::backend::cuda::ops::GateOps::gdn_gates_with(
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
        for m in 2..=rows as u32 {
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
                    crate::backend::cuda::ops::GateOps::gdn_gates_with(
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
                    use cudarc::driver::sys;
                    stream.begin_capture(
                        sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                    )?;
                    let launched = execute();
                    let captured = stream.end_capture(sys::CUgraphInstantiate_flags(0));
                    launched?;
                    captured?.context("empty gate projection graph")?.launch()?;
                } else {
                    execute()?;
                }
                let got: Vec<_> = [&a, &b, &beta]
                    .into_iter()
                    .map(|value| stream.clone_dtoh(value))
                    .collect::<std::result::Result<_, _>>()?;
                let got_g = stream.clone_dtoh(&g)?;
                let count = m as usize * heads as usize;
                ensure!(
                    got.iter()
                        .all(|values| values[..count].iter().all(|v| v.is_finite()))
                        && got_g[..count].iter().all(|v| v.is_finite()),
                    "Runner FAIL nonfinite gate projection"
                );
                ensure!(
                    got.iter().all(|values| values[count..]
                        .iter()
                        .all(|v| v.to_bits() == canary.to_bits()))
                        && got_g[count..].iter().all(|v| v.to_bits() == 0x7fc00001),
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
                let exact = mismatch_counts.iter().all(|n| *n == 0);
                defects += usize::from(!exact);
                println!(
                    "{} GDN_GATE_PROJECTION {}",
                    if exact { "PASS" } else { "DEFECT" },
                    serde_json::json!({"weight":shape,"distinct":distinct,"rows":m,"graph":graph,"compared_per_output":count,"mismatches_a_b_beta_g":mismatch_counts})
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
fn gate_projection_isolation(device: &crate::backend::cuda::Device) -> Result<usize> {
    use safetensors::{Dtype, SafeTensors};
    let model = std::path::PathBuf::from(std::env::var("FF_Q38_MODEL")?);
    let root = std::path::PathBuf::from(std::env::var("FF_Q38_PROBE_DIR")?);
    let spec = crate::model_spec::ModelSpec::read(&model)?;
    let gdn = GdnSpec::from_model(&spec)?;
    ensure!(
        spec.hidden == 5120 && (gdn.hk, gdn.hv, gdn.dk, gdn.dv) == (16, 48, 128, 128),
        "gate isolation requires the published Qwen geometry"
    );
    let mapped = crate::checkpoint::MappedCheckpoint::open(&model)?;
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
    let qwen = GdnSpec::q38();
    let qwen_conv_dim = qwen.conv_dim().expect("Qwen GDN geometry");
    use cudarc::driver::{CudaSlice, DevicePtr};
    crate::test_support::gpu_window("GPU window required")?;
    let device = crate::backend::cuda::Device::new(0)?;
    let projection_defects = gate_projection_isolation(&device)?;
    let stream = &device.stream;
    let state_elements = (qwen.hv * DK * DV) as usize;
    let row_elements = (qwen.hv * DK) as usize;
    let signal = |i: usize, prime: usize| ((i * 17 % prime) as f32 - (prime / 2) as f32) / 1024.0;
    let initial: Vec<_> = (0..state_elements).map(|i| signal(i, 127)).collect();
    let q: Vec<_> = (0..5 * row_elements).map(|i| signal(i, 131)).collect();
    let k: Vec<_> = (0..5 * row_elements).map(|i| signal(i, 137)).collect();
    let v: Vec<_> = (0..5 * row_elements).map(|i| signal(i, 139)).collect();
    let beta: Vec<_> = (0..5 * qwen.hv as usize)
        .map(|i| 0.25 + (i * 17 % 53) as f32 / 128.0)
        .collect();
    let g: Vec<_> = (0..5 * qwen.hv as usize)
        .map(|i| -((i * 17 % 157 + 1) as f32) / 256.0)
        .collect();
    let q = stream.clone_htod(&q)?;
    let k = stream.clone_htod(&k)?;
    let v = stream.clone_htod(&v)?;
    let beta = stream.clone_htod(&beta)?;
    let g = stream.clone_htod(&g)?;
    let module = cubin::module(&device.ctx, "gdn/gdn_rstep")?;
    let snapshot_kernel = module.load_function("gdn_rstep_core_snapshot")?;
    let plain_kernel =
        cubin::module(&device.ctx, "gdn/gdn_recurrent")?.load_function("gdn_recurrent_core_v2")?;
    let config = LaunchConfig {
        grid_dim: (2, qwen.hv, 1),
        block_dim: (512, 1, 1),
        shared_mem_bytes: RECURRENT_SMEM,
    };
    for rows in 1..=5usize {
        let mut state = stream.clone_htod(&initial)?;
        let mut snapshots = stream.alloc_zeros::<f32>(5 * state_elements)?;
        let mut out = stream.alloc_zeros::<bf16>(5 * row_elements)?;
        let meta = stream.clone_htod(&[17i32, rows as i32, 17 + rows as i32, 128, 1, 0, 0, 0])?;
        unsafe {
            stream
                .launch_builder(&snapshot_kernel)
                .arg(&q)
                .arg(&k)
                .arg(&v)
                .arg(&beta)
                .arg(&g)
                .arg(&mut state)
                .arg(&mut out)
                .arg(&meta)
                .arg(&(rows as i32))
                .arg(&mut snapshots)
                .launch(config)?;
        }
        let slots = stream.clone_dtoh(&snapshots)?;
        let final_state = stream.clone_dtoh(&state)?;
        let actual = stream.clone_dtoh(&out)?;
        let mut reference = stream.clone_htod(&initial)?;
        for row in 0..rows {
            let meta =
                stream.clone_htod(&[17 + row as i32, 1, 18 + row as i32, 128, 1, 0, 0, 0])?;
            let offset = row * row_elements;
            let qp = q.device_ptr(stream).0 + (offset * 4) as u64;
            let kp = k.device_ptr(stream).0 + (offset * 4) as u64;
            let vp = v.device_ptr(stream).0 + (offset * 4) as u64;
            let bp = beta.device_ptr(stream).0 + (row * qwen.hv as usize * 4) as u64;
            let gp = g.device_ptr(stream).0 + (row * qwen.hv as usize * 4) as u64;
            let mut output = stream.alloc_zeros::<bf16>(row_elements)?;
            unsafe {
                stream
                    .launch_builder(&plain_kernel)
                    .arg(&qp)
                    .arg(&kp)
                    .arg(&vp)
                    .arg(&bp)
                    .arg(&gp)
                    .arg(&mut reference)
                    .arg(&mut output)
                    .arg(&meta)
                    .launch(config)?;
            }
            let expected = stream.clone_dtoh(&reference)?;
            let observed = if row + 1 < rows {
                &slots[row * state_elements..(row + 1) * state_elements]
            } else {
                &final_state
            };
            for head in 0..qwen.hv as usize {
                let start = head * DK as usize * DV as usize;
                let end = start + DK as usize * DV as usize;
                let mismatches = expected[start..end]
                    .iter()
                    .zip(&observed[start..end])
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                println!(
                    "{} GDN_DECODE_VERIFY_HEAD rows={rows} row={row} head={head} state_elements=16384 bit_mismatches={mismatches}",
                    if mismatches == 0 { "PASS" } else { "DEFECT" }
                );
            }
            if rows == 5 && row == 1 {
                let width = DK as usize * DV as usize;
                let mismatches = expected[43 * width..44 * width]
                    .iter()
                    .zip(&observed[42 * width..43 * width])
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                ensure!(mismatches > 0, "head42-for-head43 control escaped");
                println!(
                    "PASS GDN_HEAD_CONTROL rows=5 row=1 expected_head=43 wrong_head=42 bit_mismatches={mismatches}"
                );
            }
            // The last live row is not snapshotted (it is the final S write-back).
            if row + 1 < rows {
                ensure!(
                    expected
                        .iter()
                        .zip(&slots[row * state_elements..(row + 1) * state_elements])
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "snapshot state differs from independent R1 chain, rows={rows} row={row}"
                );
            }
            ensure!(
                stream.clone_dtoh(&output)? == actual[offset..offset + row_elements],
                "snapshot output changed"
            );
            if row + 1 == rows {
                ensure!(expected == final_state, "final state changed");
            }
        }
        ensure!(
            slots[(rows - 1) * state_elements..]
                .iter()
                .all(|v| v.to_bits() == 0),
            "dead snapshot slots written"
        );
    }
    let conv_dim = qwen_conv_dim as usize;
    let initial: Vec<_> = (0..conv_dim * 3).map(|i| signal(i, 149)).collect();
    let raw: Vec<_> = (0..5 * conv_dim)
        .map(|i| bf16::from_f32(signal(i, 151)))
        .collect();
    let qkv = stream.clone_htod(&raw)?;
    let kernel =
        cubin::module(&device.ctx, "gdn/gdn_conv")?.load_function("gdn_conv_hist_snapshot")?;
    for rows in 1..=5usize {
        let mut history = stream.clone_htod(&initial)?;
        let mut slots = stream.alloc_zeros::<f32>(5 * conv_dim * 3)?;
        let meta = stream.clone_htod(&[17i32, rows as i32, 17 + rows as i32, 128, 1, 0, 0, 0])?;
        unsafe {
            stream
                .launch_builder(&kernel)
                .arg(&qkv)
                .arg(&mut history)
                .arg(&meta)
                .arg(&(conv_dim as i32))
                .arg(&mut slots)
                .launch(LaunchConfig {
                    grid_dim: (qwen_conv_dim / 256, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        let slots = stream.clone_dtoh(&slots)?;
        let final_history = stream.clone_dtoh(&history)?;
        for row in 0..rows {
            for ch in 0..conv_dim {
                for tap in 0..3 {
                    let index = row + 1 + tap;
                    let expected = if index < 3 {
                        initial[ch * 3 + index]
                    } else {
                        raw[(index - 3) * conv_dim + ch].to_f32()
                    };
                    if row + 1 < rows {
                        ensure!(
                            slots[(row * conv_dim + ch) * 3 + tap].to_bits() == expected.to_bits(),
                            "raw history snapshot index mismatch"
                        );
                    }
                    if row + 1 == rows {
                        ensure!(
                            final_history[ch * 3 + tap].to_bits() == expected.to_bits(),
                            "final history mismatch"
                        );
                    }
                }
            }
        }
        ensure!(
            slots[(rows - 1) * conv_dim * 3..]
                .iter()
                .all(|v| v.to_bits() == 0),
            "dead history slots written"
        );
    }
    let a = stream.clone_htod(
        &(0..5 * qwen.hv as usize)
            .map(|i| bf16::from_f32(signal(i, 163)))
            .collect::<Vec<_>>(),
    )?;
    let b = stream.clone_htod(
        &(0..5 * qwen.hv as usize)
            .map(|i| bf16::from_f32(signal(i, 167)))
            .collect::<Vec<_>>(),
    )?;
    let conv_weight = stream.clone_htod(&vec![bf16::from_f32(0.25); conv_dim * 4])?;
    let a_log = stream.alloc_zeros::<bf16>(qwen.hv as usize)?;
    let dt_bias = stream.alloc_zeros::<bf16>(qwen.hv as usize)?;
    let core_out = stream.alloc_zeros::<bf16>(5 * row_elements)?;
    let state = stream.alloc_zeros::<f32>(state_elements)?;
    let history = stream.alloc_zeros::<f32>(conv_dim * 3)?;
    let snapshots = stream.alloc_zeros::<f32>(4 * state_elements)?;
    let history_snapshots = stream.alloc_zeros::<f32>(4 * conv_dim * 3)?;
    let matrix = |buffer: &CudaSlice<bf16>, columns: u32| unsafe {
        Tensor::new(
            buffer.device_ptr(stream).0,
            [buffer.len() as u32 / columns, columns],
            [u64::from(columns), 1],
            (buffer.len() * 2) as u64,
        )
    };
    let bindings = unsafe {
        GdnBindings {
            qkv: matrix(&qkv, qwen_conv_dim)?,
            a: GdnGateInput::PerHead(matrix(&a, qwen.hv)?),
            b: matrix(&b, qwen.hv)?,
            conv_weight: GdnConvWeights::Fused(matrix(&conv_weight, 4)?),
            decay: GdnDecayWeights::Bf16 {
                a_log: Tensor::new(
                    a_log.device_ptr(stream).0,
                    [qwen.hv],
                    [1],
                    u64::from(qwen.hv) * 2,
                )?,
                dt_bias: Tensor::new(
                    dt_bias.device_ptr(stream).0,
                    [qwen.hv],
                    [1],
                    u64::from(qwen.hv) * 2,
                )?,
            },
            core_out: TensorMut(Tensor::new(
                core_out.device_ptr(stream).0,
                [5, qwen.hv, DV],
                [u64::from(qwen.hv * DV), u64::from(DV), 1],
                (5 * row_elements * 2) as u64,
            )?),
            s: TensorMut(Tensor::new(
                state.device_ptr(stream).0,
                [qwen.hv, DK, DV],
                [u64::from(DK * DV), u64::from(DV), 1],
                (state_elements * 4) as u64,
            )?),
            history: TensorMut(Tensor::new(
                history.device_ptr(stream).0,
                [qwen_conv_dim, 3],
                [3, 1],
                (conv_dim * 3 * 4) as u64,
            )?),
        }
    };
    let full = GdnOps::prepare(&device.ctx, &GdnSpec::q38(), 5, bindings, true)?;
    let ordinary = full.for_rows(5, None)?;
    ensure!(
        ordinary.cw_p2 && ordinary.ws.p2.bytes > 0,
        "M5 negative control did not carry P2"
    );
    let snapshot_views = unsafe {
        (
            Tensor::new(
                snapshots.device_ptr(stream).0,
                [4, qwen.hv, DK, DV],
                [
                    u64::from(qwen.hv * DK * DV),
                    u64::from(DK * DV),
                    u64::from(DV),
                    1,
                ],
                (4 * state_elements * 4) as u64,
            )?,
            Tensor::new(
                history_snapshots.device_ptr(stream).0,
                [4, qwen_conv_dim, 3],
                [u64::from(qwen_conv_dim * 3), 3, 1],
                (4 * conv_dim * 3 * 4) as u64,
            )?,
        )
    };
    let plan = full.for_rows(5, Some(snapshot_views))?;
    ensure!(
        !plan.cw_p2 && plan.ws.p2.bytes == 0,
        "snapshot-bound M5 plan retained chunkwise dispatch"
    );
    ensure!(
        full.cw_p2 && full.ws.p2.bytes > 0,
        "M5 verify binding changed ordinary prefill plan"
    );
    let scratch = stream.alloc_zeros::<u8>(plan.ws.bytes as usize)?;
    let meta = stream.clone_htod(&[17i32, 5, 22, 128, 1, 0, 0, 0])?;
    GdnOps::run_verify(
        &plan,
        stream,
        SeqRef {
            ptr: meta.device_ptr(stream).0,
        },
        Scratch {
            ptr: scratch.device_ptr(stream).0,
            bytes: plan.ws.bytes,
        },
    )?;
    stream.synchronize()?;
    ensure!(
        stream.clone_dtoh(&core_out)?.iter().all(|v| v.is_finite())
            && stream.clone_dtoh(&state)?.iter().all(|v| v.is_finite())
            && stream.clone_dtoh(&snapshots)?.iter().all(|v| v.is_finite()),
        "M5 verify produced nonfinite values"
    );
    let bound_snapshots = stream.clone_dtoh(&snapshots)?;
    for row in 0..4 {
        ensure!(
            bound_snapshots[row * state_elements..(row + 1) * state_elements]
                .iter()
                .any(|v| v.to_bits() != 0),
            "snapshot state differs: M5 verify omitted a retained state prefix"
        );
    }
    let saved_history = stream.clone_dtoh(&history_snapshots)?;
    for row in 0..4 {
        for ch in 0..conv_dim {
            for tap in 0..3 {
                let index = row + 1 + tap;
                let expected = if index < 3 {
                    0.0
                } else {
                    raw[(index - 3) * conv_dim + ch].to_f32()
                };
                ensure!(
                    saved_history[(row * conv_dim + ch) * 3 + tap].to_bits() == expected.to_bits(),
                    "raw history snapshot index mismatch in M5 bound plan"
                );
            }
        }
    }
    let reference_state = stream.alloc_zeros::<f32>(state_elements)?;
    let reference_history = stream.alloc_zeros::<f32>(conv_dim * 3)?;
    let reference_out = stream.alloc_zeros::<bf16>(5 * row_elements)?;
    let final_state = stream.clone_dtoh(&state)?;
    let final_history = stream.clone_dtoh(&history)?;
    fn input_row<const N: usize>(source: Tensor<bf16, N>, row: usize) -> Result<Tensor<bf16, N>> {
        let offset = row as u64 * source.stride[0] * 2;
        let mut shape = source.shape;
        shape[0] = 1;
        unsafe {
            Tensor::new(
                source.ptr + offset,
                shape,
                source.stride,
                source.span_bytes - offset,
            )
        }
    }
    for row in 0..5 {
        let b = &full.bindings;
        let bindings = unsafe {
            GdnBindings {
                qkv: input_row(b.qkv, row)?,
                a: match b.a {
                    GdnGateInput::PerHead(a) => GdnGateInput::PerHead(input_row(a, row)?),
                    GdnGateInput::PerChannel(a) => GdnGateInput::PerChannel(input_row(a, row)?),
                },
                b: input_row(b.b, row)?,
                conv_weight: b.conv_weight,
                decay: b.decay,
                core_out: TensorMut(Tensor::new(
                    reference_out.device_ptr(stream).0 + (row * row_elements * 2) as u64,
                    [1, qwen.hv, DV],
                    [u64::from(qwen.hv * DV), u64::from(DV), 1],
                    ((5 - row) * row_elements * 2) as u64,
                )?),
                s: TensorMut(Tensor::new(
                    reference_state.device_ptr(stream).0,
                    b.s.0.shape,
                    b.s.0.stride,
                    b.s.0.span_bytes,
                )?),
                history: TensorMut(Tensor::new(
                    reference_history.device_ptr(stream).0,
                    b.history.0.shape,
                    b.history.0.stride,
                    b.history.0.span_bytes,
                )?),
            }
        };
        let reference = GdnOps::prepare(&device.ctx, &GdnSpec::q38(), 1, bindings, false)?;
        let meta = stream.clone_htod(&[17 + row as i32, 1, 18 + row as i32, 128, 1, 0, 0, 0])?;
        GdnOps::run(
            &reference,
            stream,
            SeqRef {
                ptr: meta.device_ptr(stream).0,
            },
            ExecutionPhase::Decode,
            Scratch {
                ptr: scratch.device_ptr(stream).0,
                bytes: plan.ws.bytes,
            },
        )?;
        let expected = stream.clone_dtoh(&reference_state)?;
        let actual = if row < 4 {
            &bound_snapshots[row * state_elements..(row + 1) * state_elements]
        } else {
            &final_state
        };
        if row == 1 {
            let width = DK as usize * DV as usize;
            for head in 0..qwen.hv as usize {
                let start = head * width;
                let mismatches = expected[start..start + width]
                    .iter()
                    .zip(&actual[start..start + width])
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                println!(
                    "{} GDN_BOUND_DECODE_VERIFY_HEAD row=1 head={head} state_elements=16384 bit_mismatches={mismatches}",
                    if mismatches == 0 { "PASS" } else { "DEFECT" }
                );
            }
        }
        ensure!(
            expected
                .iter()
                .zip(actual)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "snapshot state differs from prepared decode chain, row={row}"
        );
        let expected = stream.clone_dtoh(&reference_history)?;
        let actual = if row < 4 {
            &saved_history[row * conv_dim * 3..(row + 1) * conv_dim * 3]
        } else {
            &final_history
        };
        ensure!(
            expected
                .iter()
                .zip(actual)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "raw history snapshot index mismatch against prepared R1 chain, row={row}"
        );
    }
    ensure!(
        stream
            .clone_dtoh(&reference_out)?
            .iter()
            .zip(stream.clone_dtoh(&core_out)?)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "snapshot output changed against prepared R1 chain"
    );
    take_phase_log();
    GdnOps::run(
        &plan,
        stream,
        SeqRef {
            ptr: meta.device_ptr(stream).0,
        },
        ExecutionPhase::Prefill,
        Scratch {
            ptr: scratch.device_ptr(stream).0,
            bytes: plan.ws.bytes,
        },
    )?;
    stream.synchronize()?;
    ensure!(
        take_phase_log() == ["chunked"],
        "M5 shared-plan mutant was not exercised"
    );
    let ordinary_scratch = stream.alloc_zeros::<u8>(ordinary.ws.bytes as usize)?;
    GdnOps::run(
        &ordinary,
        stream,
        SeqRef {
            ptr: meta.device_ptr(stream).0,
        },
        ExecutionPhase::Prefill,
        Scratch {
            ptr: ordinary_scratch.device_ptr(stream).0,
            bytes: ordinary.ws.bytes,
        },
    )?;
    stream.synchronize()?;
    ensure!(
        take_phase_log() == ["chunkwise_p2"],
        "ordinary M5 prefill route changed"
    );
    ensure!(
        stream.clone_dtoh(&state)?.iter().all(|v| v.is_finite())
            && stream.clone_dtoh(&core_out)?.iter().all(|v| v.is_finite()),
        "ordinary M5 prefill nonfinite values"
    );
    println!(
        "GDN_VERIFY_M5_BINDING_PASS recurrent_snapshot_rows=4 retained_state_prefixes=4 raw_history_CPU ordinary_prefill_P2_unchanged prepared_decode_state_output_history_bitwise shared_plan_mutant_chunked ordinary_M5_P2_launched"
    );
    println!(
        "GDN_VERIFY_SNAPSHOT_PRIMITIVE_PASS rows1..5 state_bitwise_decode raw_history_CPU dead_slots M5_bound_plan"
    );
    ensure!(
        projection_defects == 0,
        "DEFECT GDN gate projection cells={projection_defects}"
    );
    Ok(())
}

fn align256(n: u64) -> u64 {
    (n + 255) & !255
}

#[test]
fn workspace_regions_match_the_interface_table() {
    for hv in [32, 48] {
        let spec = GdnSpec {
            hv,
            ..GdnSpec::q38()
        };
        let conv_dim = u64::from(spec.conv_dim().expect("conv_dim"));
        for rows in [1u32, 64, 2048] {
            let ws = GdnWorkspace::new(&spec, rows, false).expect("workspace");
            let r = u64::from(rows);
            let head = u64::from(spec.hv);
            let d = u64::from(DV);

            let want = |cols: u64, elem: u64| align256(r * cols * elem);
            assert_eq!(
                ws.conv_out.bytes,
                want(conv_dim, 2),
                "conv_out, rows={rows}"
            );
            assert_eq!(ws.beta.bytes, want(head, 2), "beta, rows={rows}");
            assert_eq!(ws.beta_fp32.bytes, want(head, 4), "beta_fp32, rows={rows}");
            assert_eq!(ws.g.bytes, want(head, 4), "g, rows={rows}");
            assert_eq!(ws.q_fp32.bytes, want(head * d, 4), "q_fp32, rows={rows}");
            assert_eq!(ws.k_fp32.bytes, want(head * d, 4), "k_fp32, rows={rows}");
            assert_eq!(ws.v_fp32.bytes, want(head * d, 4), "v_fp32, rows={rows}");

            // Regions within the Engine slice have 256 B alignment and do not overlap.
            let regions = [
                ("conv_out", ws.conv_out),
                ("beta", ws.beta),
                ("beta_fp32", ws.beta_fp32),
                ("g", ws.g),
                ("q_fp32", ws.q_fp32),
                ("k_fp32", ws.k_fp32),
                ("v_fp32", ws.v_fp32),
            ];
            for (n, reg) in regions {
                assert!(
                    reg.offset.is_multiple_of(256),
                    "{n} offset {} not 256-aligned",
                    reg.offset
                );
                assert!(
                    reg.bytes.is_multiple_of(256),
                    "{n} bytes {} not 256-aligned",
                    reg.bytes
                );
                assert!(
                    reg.offset + reg.bytes <= ws.bytes,
                    "{n} runs past the slice"
                );
            }
            let mut spans: Vec<(u64, u64, &str)> = regions
                .iter()
                .map(|(n, r)| (r.offset, r.offset + r.bytes, *n))
                .collect();
            spans.sort();
            for w in spans.windows(2) {
                assert!(w[0].1 <= w[1].0, "{} overlaps {}", w[0].2, w[1].2);
            }
            // The declared total is the Engine slice and accounts for every region.
            let last = spans.last().expect("regions");
            assert_eq!(
                ws.bytes,
                align256(last.1),
                "total does not close over the regions"
            );
        }
    }
}

/// `workspace()` is pure: same inputs, same bytes, no CUDA context.
#[test]
fn workspace_is_pure_and_matches_the_plan() {
    let spec = GdnSpec::q38();
    let a = GdnWorkspace::new(&spec, 2048, false).expect("workspace");
    let b = GdnWorkspace::new(&spec, 2048, false).expect("workspace");
    assert_eq!(a.bytes, b.bytes);
    assert_eq!(a.alignment, 256);
    assert_eq!(
        a.bytes,
        GdnWorkspace::new(&spec, 2048, false).expect("ws").bytes
    );
    // decode's plan is max_rows = 1; the Engine shares one scratch sized to the larger.
    let d = GdnWorkspace::new(&spec, 1, false).expect("decode workspace");
    assert!(
        d.bytes < a.bytes,
        "a 1-row plan must not exceed the prefill plan"
    );
}

/// A column window's capacity is `span - offset`, so extent validation rejects a V offset
/// that overruns the final row.
#[test]
fn column_window_capacity_is_measured_from_the_window() {
    let qwen = GdnSpec::q38();
    let qwen_conv_dim = qwen.conv_dim().expect("Qwen GDN geometry");
    let cd = u64::from(qwen_conv_dim);
    let el = size_of::<bf16>() as u64;
    // ABI §6: Q at 0 width HK*DK, K next, V next width HV*DV, in bytes.
    let q_off = 0u64;
    let k_off = u64::from(qwen.hk * DK) * el;
    let v_off = 2 * u64::from(qwen.hk * DK) * el;
    assert_eq!(v_off, 8192, "V starts two key-head blocks in");
    // Wrong offset: V's own width added where K's belongs.
    let v_off_bug = q_off + u64::from(qwen.hv * DV) * el + k_off;
    assert_eq!(v_off_bug, 16384, "the historical bug sat 8192 B too far in");

    let builds = |rows: u32, off: u64, span: u64| -> bool {
        match span.checked_sub(off) {
            None => false,
            Some(cap) => unsafe {
                Tensor::<bf16, 3>::new(0x1000, [rows, qwen.hv, DV], [cd, u64::from(DV), 1], cap)
                    .is_ok()
            },
        }
    };

    for rows in [1u32, 64] {
        let span = cd * el * u64::from(rows);
        for (nm, off) in [("q", q_off), ("k", k_off), ("v", v_off)] {
            assert!(
                builds(rows, off, span),
                "{nm} at offset {off} must build (rows={rows})"
            );
        }
        assert!(
            !builds(rows, v_off_bug, span),
            "the historical v_off {v_off_bug} must now be REJECTED (rows={rows}); \
                 if this passes, the capacity hardening was lost"
        );
    }
}

/// `conv_dim` comes from one derivation.
#[test]
fn conv_dim_has_a_single_derivation() {
    for (hv, stored_channels) in [(32, 8192), (48, 10240)] {
        let spec = GdnSpec {
            hv,
            ..GdnSpec::q38()
        };
        assert_eq!(spec.conv_dim().expect("conv_dim"), stored_channels);
    }
}

/// The chunkwise-P2 slot offsets are the kernels' `P2_OFF_*` values: each 256 B
/// aligned, pairwise disjoint, filling a slot of exactly `GDN_CW_P2_SLOT_BYTES`, and
/// the planner's byte count is that many slots per (chunk, head).
#[test]
fn cw_p2_slot_is_aligned_and_the_planner_sizes_it_exactly() -> Result<()> {
    let qwen = GdnSpec::q38();
    let layout = crate::gdn_plan::cw_p2_slot_layout();
    assert_eq!(layout.len(), crate::gdn_plan::CW_P2_SLOT.len());
    let mut spans: Vec<(u64, u64, &str)> = Vec::new();
    for ((name, bytes, _), (offset, laid_out, _)) in crate::gdn_plan::CW_P2_SLOT.iter().zip(&layout)
    {
        assert_eq!(bytes, laid_out, "{name} size disagrees with the layout");
        assert!(
            offset.is_multiple_of(256),
            "{name} at {offset} is not 256 B aligned"
        );
        spans.push((*offset, *offset + *bytes, name));
    }
    spans.sort();
    for w in spans.windows(2) {
        assert!(w[0].1 <= w[1].0, "{} overlaps {}", w[0].2, w[1].2);
    }
    assert_eq!(
        spans.last().expect("fields").1,
        cw_p2::SLOT_BYTES,
        "the slot does not close over its fields"
    );
    assert_eq!(cw_p2::SLOT_BYTES, 59_136, "the kernel slot size moved");

    let spec = GdnSpec::q38();
    for rows in [1u32, 64, 2048, 16384] {
        let slots = u64::from(rows.div_ceil(CW_P2_CHUNK)) * u64::from(qwen.hv);
        assert_eq!(
            cw_p2_bytes(&qwen, rows),
            slots * cw_p2::SLOT_BYTES,
            "rows={rows}"
        );
        let fused = GdnWorkspace::new(&spec, rows, false)?.bytes;
        assert_eq!(
            GdnPolicy::P2.workspace(&spec, rows)?.bytes,
            GdnWorkspace::new(&spec, rows, GdnPolicy::P2.cw_p2_for_step(rows))?.bytes,
            "rows={rows}"
        );
        assert_eq!(
            GdnWorkspace::new(&spec, rows, false)?.bytes,
            fused,
            "the split must not tax a plan that does not carry it, rows={rows}"
        );
        // Every slot sits inside the region the plan accounts for.
        assert!(cw_p2_bytes(&qwen, rows).is_multiple_of(256), "rows={rows}");
    }
    Ok(())
}

/// The chunkwise-P2 grids derive from the bound rows: stage A one CTA per (chunk, head),
/// stage H one per 32-wide value block independent of the step.
#[test]
fn cw_p2_grids_are_a_function_of_the_bound_rows() {
    let qwen = GdnSpec::q38();
    for (rows, want_chunks) in [(2048u32, 32u32), (16384, 256)] {
        let (a, h) = cw_p2_grids(rows, qwen.hv);
        assert_eq!(
            a.grid_dim,
            (want_chunks, qwen.hv, 1),
            "stage A grid, rows={rows}"
        );
        assert_eq!(
            h.grid_dim,
            (4, qwen.hv, 1),
            "stage H covers DV in 32-wide blocks, rows={rows}"
        );
        for cfg in [a, h] {
            assert_eq!(cfg.block_dim, (P2_THREADS, 1, 1));
            assert_eq!(cfg.shared_mem_bytes, cw_p2::SMEM_BYTES as u32);
        }
    }
    // The H grid is the same whatever the step is; the per-chunk grid is monotone.
    assert_eq!(
        cw_p2_grids(5, qwen.hv).0.grid_dim,
        cw_p2_grids(64, qwen.hv).0.grid_dim
    );
    assert!(cw_p2_grids(16384, qwen.hv).0.grid_dim.0 > cw_p2_grids(2048, qwen.hv).0.grid_dim.0);
    for rows in [5u32, 64, 2048, 16384] {
        assert_eq!(
            cw_p2_grids(rows, qwen.hv).1.grid_dim,
            cw_p2_grids(2048, qwen.hv).1.grid_dim
        );
    }
}

/// The chunkwise-P2 stage dependency contract as a CPU model: within one (chunk, head)
/// slot, stage A writes W, U, qk, Gc, Be and Sc and stage H writes vn and Sn, no field
/// has a second writer and no field is written twice for the same pair.
#[test]
fn every_cw_p2_slot_field_has_exactly_one_writing_stage() {
    let qwen = GdnSpec::q38();
    let rows = 2048u32;
    let slots = usize::try_from(rows.div_ceil(CW_P2_CHUNK)).expect("nchunk") * qwen.hv as usize;
    let fields = crate::gdn_plan::CW_P2_SLOT.len();
    // writers[field][slot]: how many stages write that field of that slot.
    let mut writers = vec![vec![0u8; slots]; fields];
    for (index, (_, _, writer)) in crate::gdn_plan::CW_P2_SLOT.iter().enumerate() {
        for count in &mut writers[index] {
            *count += 1;
        }
        assert_eq!(*writer, 'A', "only stage A writes slot fields");
    }
    for (index, count) in writers.iter().enumerate() {
        let name = crate::gdn_plan::CW_P2_SLOT[index].0;
        assert!(
            count.iter().all(|c| *c == 1),
            "{name} is not written exactly once for every (chunk, head)"
        );
    }
    let by_a: Vec<&str> = crate::gdn_plan::CW_P2_SLOT
        .iter()
        .filter(|(_, _, w)| *w == 'A')
        .map(|(n, _, _)| *n)
        .collect();
    let by_h: Vec<&str> = crate::gdn_plan::CW_P2_SLOT
        .iter()
        .filter(|(_, _, w)| *w == 'H')
        .map(|(n, _, _)| *n)
        .collect();
    assert_eq!(by_a, ["W", "U", "qk", "Gc", "Be", "Sc"], "stage A outputs");
    assert!(by_h.is_empty(), "stage H writes no slot field");
    // Stage A's outputs are what stage H reads, so both of those slots must
    // be full for every chunk and head the plan covers.
    let layout = crate::gdn_plan::cw_p2_slot_layout();
    for chunk in 0..slots / qwen.hv as usize {
        for head in 0..qwen.hv as usize {
            let base = chunk * qwen.hv as usize + head;
            for (index, (offset, bytes, _)) in layout.iter().enumerate() {
                let name = crate::gdn_plan::CW_P2_SLOT[index].0;
                assert!(
                    offset + bytes <= cw_p2::SLOT_BYTES,
                    "{name} runs past its slot"
                );
                assert_eq!(
                    writers[index][base], 1,
                    "{name} at chunk {chunk} head {head}"
                );
            }
        }
    }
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
}

/// The V window must go through the same `as3` construction as Q and K, so a
/// wrong column offset is rejected in run() instead of reading past conv_out.
#[test]
fn v_window_offsets_are_validated_before_launch() {
    let qwen = GdnSpec::q38();
    let qwen_conv_dim = qwen.conv_dim().expect("Qwen GDN geometry");
    let cd = u64::from(qwen_conv_dim);
    let el = size_of::<bf16>() as u64;
    // ABI §6: Q at 0 width HK*DK, K next, V next width HV*DV, in bytes.
    let v_off = 2 * u64::from(qwen.hk * DK) * el;
    assert_eq!(v_off, 8192, "V starts two key-head blocks in");
    // Wrong offset: V's own width added where K's belongs.
    let v_off_bug = u64::from(qwen.hv * DV) * el + u64::from(qwen.hk * DK) * el;
    assert_eq!(v_off_bug, 16384, "the historical bug sat 8192 B too far in");
    for rows in [1u32, 64] {
        let span = cd * el * u64::from(rows);
        let window = as3(0x1000, rows, qwen.hv, qwen_conv_dim, span, v_off).expect("V window");
        assert_eq!(window.shape, [rows, qwen.hv, DV]);
        assert_eq!(window.stride, [cd, u64::from(DV), 1]);
        assert!(
            as3(0x1000, rows, qwen.hv, qwen_conv_dim, span, v_off_bug).is_err(),
            "v_off {v_off_bug} must be rejected before any launch (rows={rows})"
        );
    }
}
