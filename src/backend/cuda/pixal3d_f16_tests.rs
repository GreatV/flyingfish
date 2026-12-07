#[test]
#[cfg(feature = "cuda")]
#[ignore = "requires admitted CUDA and FF_F16_QKV_FIXTURES"]
fn hi3d_qkv_preparation_identity_gpu() -> Result<()> {
    use cudarc::driver::sys::{self, CUfunction_attribute as F};
    let fixture: Value = serde_json::from_slice(&std::fs::read(
        env_path("FF_F16_QKV_FIXTURES")?.join("qkv.json"),
    )?)?;
    let models = fixture["models"]
        .as_array()
        .context("QKV model inputs missing")?;
    ensure!(
        models.len() == 2,
        "QKV fixture requires both published models"
    );
    let device = Device::new(0)?;
    let snapshot = |buffers: &[CudaSlice<f16>]| -> Result<Vec<Vec<f16>>> {
        buffers
            .iter()
            .map(|buffer| Ok(device.stream.clone_dtoh(buffer)?))
            .collect()
    };
    let different_bits = |left: &[Vec<f16>], right: &[Vec<f16>]| -> u64 {
        left.iter()
            .flatten()
            .zip(right.iter().flatten())
            .map(|(a, b)| u64::from((a.to_bits() ^ b.to_bits()).count_ones()))
            .sum()
    };
    let mut defects = 0;
    let mut cells = 0;
    let mut controls = 0;
    for (component, model) in ["transformer_512", "transformer_1024"]
        .into_iter()
        .zip(models)
    {
        ensure!(
            model["component"] == component && model["gamma_layout"] == serde_json::json!([22, 96]),
            "QKV model identity/gamma layout differs"
        );
        let spec: crate::pixal3d::Hi3DFlowSpec = serde_json::from_value(model["config"].clone())?;
        ensure!(
            spec.model_channels == 2112 && spec.num_heads == 22 && spec.num_blocks == 24,
            "QKV published head geometry differs"
        );
        let spec = spec.flow_spec();
        let kernels = Kernels::load::<f16>(&device, &spec)?;
        let fused = kernels.qkv_prepare.as_ref().context("QKV kernel missing")?;
        let blocks = fused.occupancy_max_active_blocks_per_multiprocessor(128, 0, None)?;
        let old_warps = [
            (&kernels.unpack, 256),
            (&kernels.rope, 256),
            (&kernels.l2, 32),
        ]
        .iter()
        .map(|(kernel, threads)| -> Result<_> {
            Ok(
                kernel.occupancy_max_active_blocks_per_multiprocessor(*threads, 0, None)? * threads
                    / 32,
            )
        })
        .collect::<Result<Vec<_>>>()?;
        let local = fused.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
        ensure!(
            local == 0 && old_warps.iter().all(|&old| blocks * 4 >= old),
            "QKV preparation spills or reduces resident warps"
        );
        println!(
            "F16_QKV_RESOURCES registers={} local_bytes={local} shared_bytes={} active_blocks={blocks} active_warps={} separate_active_warps={old_warps:?}",
            fused.get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)?,
            fused.get_attribute(F::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?,
            blocks * 4
        );
        let block_inputs = model["blocks"]
            .as_array()
            .context("QKV block inputs missing")?;
        ensure!(
            block_inputs.len() == 2,
            "QKV fixture requires first and last blocks"
        );
        for (block, input) in [0, 23].into_iter().zip(block_inputs) {
            ensure!(input["index"] == block, "QKV fixture block order differs");
            let gamma = ["q", "k"]
                .iter()
                .map(|part| -> Result<Vec<f32>> {
                    input[format!("{part}_gamma")]
                        .as_array()
                        .context("QKV gamma missing")?
                        .iter()
                        .map(|v| Ok(v.as_f64().context("QKV gamma is not numeric")? as f32))
                        .collect()
                })
                .collect::<Result<Vec<_>>>()?;
            ensure!(
                gamma
                    .iter()
                    .all(|g| g.len() == 2112 && g.iter().all(|x| x.is_finite())),
                "QKV gamma layout/nonfinite"
            );
            let gamma = gamma
                .iter()
                .map(|g| Ok(device.stream.clone_htod(g)?))
                .collect::<Result<Vec<_>>>()?;
            for rows in [1usize, 3, 31, 33, 2548, 13019, 22775] {
                let count = rows * 2112;
                let packed = (0..3 * count)
                    .map(|i| {
                        if i % 2112 < 96 {
                            f16::from_bits(if i & 1 == 0 { 0 } else { 0x8000 })
                        } else if i % 101 == 0 {
                            f16::from_bits(1 + (i % 31) as u16)
                        } else {
                            f16::from_f32(((i * 37 % 97) as f32 - 48.0) / 19.0)
                        }
                    })
                    .collect::<Vec<_>>();
                let packed = device.stream.clone_htod(&packed)?;
                let sites = SparseSites::new(
                    (0..rows)
                        .map(|i| {
                            [
                                0,
                                (i / 4096) as i32,
                                ((i / 64) % 64) as i32,
                                (i % 64) as i32,
                            ]
                        })
                        .collect(),
                )?;
                let phases = spatial_phases(&device, &kernels, &sites)?;
                let sentinel = f16::from_f32(-123.0);
                let allocate = || -> Result<Vec<CudaSlice<f16>>> {
                    (0..3)
                        .map(|_| Ok(device.stream.clone_htod(&vec![sentinel; count + 8])?))
                        .collect()
                };
                let expected = allocate()?;
                let actual = allocate()?;
                let temporary = device.stream.alloc_zeros::<f16>(count)?;
                let inputs = [
                    ptr(&packed, &device),
                    ptr(&phases, &device),
                    ptr(&gamma[0], &device),
                    ptr(&gamma[1], &device),
                ];
                let out = [
                    ptr(&actual[0], &device),
                    ptr(&actual[1], &device),
                    ptr(&actual[2], &device),
                ];
                kernels.prepare_qkv_separate(
                    &device,
                    inputs,
                    [
                        ptr(&expected[0], &device),
                        ptr(&temporary, &device),
                        ptr(&expected[1], &device),
                        ptr(&expected[2], &device),
                    ],
                    rows,
                )?;
                kernels.prepare_qkv(&device, inputs, out, rows)?;
                let reference = snapshot(&expected)?;
                let eager = snapshot(&actual)?;
                ensure!(
                    reference
                        .iter()
                        .chain(&eager)
                        .all(|a| a[..count].iter().all(|v| v.is_finite())
                            && a[count..].iter().all(|v| *v == sentinel)),
                    "QKV nonfinite/guard failure"
                );
                let bits = different_bits(&reference, &eager);
                defects += usize::from(bits != 0);
                device
                    .stream
                    .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                kernels.prepare_qkv(&device, inputs, out, rows)?;
                let graph = device
                    .stream
                    .end_capture(sys::CUgraphInstantiate_flags(0))?
                    .context("QKV graph missing")?;
                let mut nodes = 0;
                unsafe {
                    sys::cuGraphGetNodes(graph.cu_graph(), std::ptr::null_mut(), &mut nodes)
                        .result()?;
                }
                ensure!(nodes == 1, "QKV graph must contain one kernel");
                let mut node = std::ptr::null_mut();
                let mut params = std::mem::MaybeUninit::uninit();
                unsafe {
                    sys::cuGraphGetNodes(graph.cu_graph(), &mut node, &mut nodes).result()?;
                    sys::cuGraphKernelNodeGetParams_v2(node, params.as_mut_ptr()).result()?;
                    let params = params.assume_init();
                    ensure!(
                        params.func == fused.cu_function()
                            && params.blockDimX == 128
                            && params.gridDimX as usize == (rows * 22).div_ceil(4)
                            && params.sharedMemBytes == 0,
                        "QKV captured launch differs"
                    );
                }
                graph.launch()?;
                let captured = snapshot(&actual)?;
                ensure!(
                    captured
                        .iter()
                        .all(|a| a[..count].iter().all(|v| v.is_finite())
                            && a[count..].iter().all(|v| *v == sentinel)),
                    "QKV graph nonfinite/guard failure"
                );
                let graph_bits = different_bits(&reference, &captured);
                defects += usize::from(graph_bits != 0);
                println!(
                    "{} F16_QKV_IDENTITY component={component} block={block} rows={rows} heads=22 dim=96 output_bits={bits} graph_bits={graph_bits} threshold_bits=0 kernel_nodes=1",
                    if bits == 0 && graph_bits == 0 {
                        "PASS"
                    } else {
                        "DEFECT"
                    }
                );
                if rows == 33 && component == "transformer_512" && block == 0 {
                    kernels.prepare_qkv(&device, inputs, out, rows - 1)?;
                    let wrong = snapshot(&actual)?;
                    let prefix = (rows - 1) * 2112;
                    let q_bits: u64 = reference[0][..prefix]
                        .iter()
                        .zip(&wrong[0][..prefix])
                        .map(|(a, b)| u64::from((a.to_bits() ^ b.to_bits()).count_ones()))
                        .sum();
                    let changes = reference[1..]
                        .iter()
                        .zip(&wrong[1..])
                        .flat_map(|(a, b)| a[..prefix].iter().zip(&b[..prefix]))
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    defects += usize::from(q_bits != 0 || changes == 0);
                    println!(
                        "{} F16_QKV_HEAD_STRIDE_CONTROL expected_stride={rows} wrong_stride={} q_prefix_bits={q_bits} kv_changes={changes}",
                        if q_bits == 0 && changes > 0 {
                            "PASS"
                        } else {
                            "DEFECT"
                        },
                        rows - 1
                    );
                    controls += 1;
                }
                cells += 1;
            }
        }
    }
    println!(
        "F16_QKV_PREPARATION_RESULT cells={cells} controls={controls} defects={defects} threshold_bits=0 eager_graph=true"
    );
    ensure!(
        cells == 28 && controls == 1 && defects == 0,
        "QKV preparation candidate defects"
    );
    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "requires admitted CUDA and published Hi3D F16 checkpoints"]
fn hi3d_norm_silu_published_identity_gpu() -> Result<()> {
    norm_silu_identity(true)
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "requires admitted CUDA and FF_F16_QKV_FIXTURES configs"]
fn hi3d_norm_silu_synthetic_identity_gpu() -> Result<()> {
    norm_silu_identity(false)
}

#[cfg(feature = "cuda")]
fn norm_silu_identity(published: bool) -> Result<()> {
    for (rung, n, p, expected) in [
        (512, 11295, 2548, 83),
        (1024, 57439, 13019, 89),
        (1536, 99928, 22775, 91),
    ] {
        let times = heun_schedule(n, 25)?;
        let forwards = times
            .iter()
            .flat_map(|&(time, next)| [time, next])
            .map(|t| {
                1 + usize::from(
                    if t >= 1.0 {
                        4.0
                    } else if t >= 0.7 {
                        10.0 * (t * t)
                    } else {
                        1.0
                    } != 1.0,
                )
            })
            .sum::<usize>();
        ensure!(forwards == expected, "norm epilogue schedule count differs");
        let norm1_bytes = 4 * forwards * (4992 * n + 256 * p);
        let norm2_bytes = 8 * forwards * (384 * n + 1056 * p);
        println!(
            "F16_NORM_SILU_COUNTED rung={rung} rows={n} parents={p} forwards={forwards} removed_launches={} norm1_boundary_B={norm1_bytes} norm2_boundary_B={norm2_bytes} source_boundary_B={} timing=false",
            12 * forwards,
            norm1_bytes + norm2_bytes
        );
    }
    let d = Device::new(0)?;
    let fixture: Value = if published {
        Value::Null
    } else {
        serde_json::from_slice(&std::fs::read(
            env_path("FF_F16_QKV_FIXTURES")?.join("qkv.json"),
        )?)?
    };
    let (mut cells, mut defects, mut controls) = (0, 0, 0);
    for (owner, component) in ["transformer_512", "transformer_1024"]
        .into_iter()
        .enumerate()
    {
        let checkpoint = if published {
            Some(Hi3DFlowCheckpoint::open(
                &env_path("FF_HI3D_MODEL")?,
                component,
            )?)
        } else {
            None
        };
        let spec = if let Some(c) = &checkpoint {
            c.spec.flow_spec()
        } else {
            ensure!(
                fixture["models"][owner]["component"] == component,
                "norm SiLU fixture owner differs"
            );
            serde_json::from_value::<crate::pixal3d::Hi3DFlowSpec>(
                fixture["models"][owner]["config"].clone(),
            )?
            .flow_spec()
        };
        ensure!(
            spec.model_channels == 2112 && spec.num_heads == 22 && spec.num_blocks == 24,
            "norm SiLU published geometry differs"
        );
        let tensors = checkpoint
            .as_ref()
            .map(|c| c.mapped.component_tensors())
            .transpose()?;
        let load = |name: &str, width: usize, half: bool| -> Result<Vec<f32>> {
            let values = if let Some(tensors) = &tensors {
                let t = tensors
                    .get(name)
                    .with_context(|| format!("missing norm SiLU parameter {name}"))?;
                ensure!(
                    t.shape == [width] && t.dtype == if half { "F16" } else { "F32" },
                    "norm SiLU parameter layout {name}"
                );
                if half {
                    t.data
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|v| f16::from_le_bytes(*v).to_f32())
                        .collect()
                } else {
                    t.data
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|v| f32::from_le_bytes(*v))
                        .collect()
                }
            } else {
                (0..width)
                    .map(|i| {
                        let v = ((i * 37 + name.len() * 131 + owner * 997) % 65521) as f32
                            / 65521.0
                            - 0.5;
                        if name.ends_with("weight") {
                            1.0 + v
                        } else {
                            v / 8.0
                        }
                    })
                    .collect::<Vec<_>>()
            };
            ensure!(
                values.len() == width && values.iter().all(|v| v.is_finite()),
                "invalid norm SiLU parameters"
            );
            Ok(values)
        };
        let mut k = Kernels::load::<f16>(&d, &spec)?;
        for (name, input, hidden, parent) in [
            ("input_blocks.0", 256, 128, false),
            ("input_blocks.1", 256, 1056, true),
            ("out_blocks.0", 4224, 128, false),
            ("out_blocks.1", 512, 128, false),
        ] {
            let weight =
                d.stream
                    .clone_htod(&load(&format!("{name}.norm1.weight"), input, false)?)?;
            let bias = d
                .stream
                .clone_htod(&load(&format!("{name}.norm1.bias"), input, false)?)?;
            let parameters = load(&format!("{name}.emb_layers.1.bias"), 2 * hidden, true)?
                .into_iter()
                .map(f16::from_f32)
                .collect::<Vec<_>>();
            let parameters = d.stream.clone_htod(&parameters)?;
            for modulated in [false, true] {
                let width = if modulated { hidden } else { input };
                let affine = if modulated {
                    [0, 0]
                } else {
                    [ptr(&weight, &d), ptr(&bias, &d)]
                };
                let modulation = if modulated { ptr(&parameters, &d) } else { 0 };
                let full = if parent {
                    [2548, 13019, 22775]
                } else {
                    [11295, 57439, 99928]
                };
                for rows in [1, 3, 31, 33, 257].into_iter().chain(full) {
                    let result = norm_silu_case(&d, &mut k, [rows, width], affine, modulation)?;
                    println!(
                        "{} F16_NORM_SILU_IDENTITY component={component} published={published} role={name} rows={rows} width={width} modulated={modulated} defects={result} threshold_bits=0 eager_graph=true in_out_place=true",
                        if result == 0 { "PASS" } else { "DEFECT" }
                    );
                    defects += result;
                    cells += 1;
                }
            }
        }
        if controls == 0 {
            defects += usize::from(!norm_silu_round_control(&d, &mut k)?);
            controls += 1;
        }
    }
    println!(
        "F16_NORM_SILU_RESULT published={published} cells={cells} controls={controls} defects={defects} threshold_bits=0 timing=false"
    );
    ensure!(
        cells == 128 && controls == 1 && defects == 0,
        "norm SiLU candidate defects"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn norm_silu_case(
    d: &Device,
    k: &mut Kernels,
    shape: [usize; 2],
    affine: [u64; 2],
    modulation: u64,
) -> Result<usize> {
    use cudarc::driver::sys;
    let [rows, width] = shape;
    let count = rows
        .checked_mul(width)
        .context("norm SiLU extent overflow")?;
    let sentinel = f16::from_f32(-123.0);
    let mut initial = vec![sentinel; count + 16];
    for (i, v) in initial[8..8 + count].iter_mut().enumerate() {
        *v = match i % 127 {
            0 => f16::from_bits(1 + (i % 31) as u16),
            1 => f16::from_bits(if i & 1 == 0 { 0 } else { 0x8000 }),
            _ => f16::from_f32(((i * 37 % 65521) as f32 - 32760.0) / 16381.0),
        };
    }
    let mut input = d.stream.clone_htod(&initial)?;
    let output = d.stream.clone_htod(&vec![sentinel; count + 16])?;
    let input_ptr = ptr(&input, d) + 16;
    let output_ptr = ptr(&output, d) + 16;
    let launch = |k: &Kernels, inplace: bool| {
        k.norm_silu(
            d,
            input_ptr,
            if inplace { input_ptr } else { output_ptr },
            shape,
            affine,
            modulation,
        )
    };
    let read = |buffer: &CudaSlice<f16>| -> Result<Vec<f16>> {
        let values = d.stream.clone_dtoh(buffer)?;
        ensure!(
            values[..8]
                .iter()
                .chain(&values[8 + count..])
                .all(|&v| v == sentinel)
                && values[8..8 + count].iter().all(|v| v.is_finite()),
            "norm SiLU guard/nonfinite failure"
        );
        Ok(values)
    };
    let capture = |k: &Kernels, inplace: bool| -> Result<cudarc::driver::CudaGraph> {
        d.finish_upload()?;
        d.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let result = launch(k, inplace);
        let graph = d.stream.end_capture(sys::CUgraphInstantiate_flags(0));
        result?;
        graph?.context("norm SiLU graph missing")
    };
    k.norm_silu_reference = true;
    launch(k, false)?;
    let expected = read(&output)?;
    launch(k, false)?;
    let repeat_bits = context_projection_bits(&expected, &read(&output)?)?;
    let graph = capture(k, false)?;
    let reference_nodes = producer_graph_resources(&graph)?;
    let names = reference_nodes
        .iter()
        .map(|v| {
            v["function"]
                .as_str()
                .context("norm reference graph has nonkernel node")
        })
        .collect::<Result<BTreeSet<_>>>()?;
    let mut required = BTreeSet::from(["q38_layer_norm_f16_fma", "vision_silu_f16"]);
    if modulation != 0 {
        required.insert("row_modulate_f16");
    }
    ensure!(
        reference_nodes.len() == required.len() && names == required,
        "wrong norm SiLU reference graph"
    );
    graph.launch()?;
    let reference_graph_bits = context_projection_bits(&expected, &read(&output)?)?;
    ensure!(
        repeat_bits == 0 && reference_graph_bits == 0,
        "norm SiLU reference noise"
    );
    k.norm_silu_reference = false;
    let mut defects = 0;
    for inplace in [false, true] {
        if inplace {
            d.stream.memcpy_htod(&initial, &mut input)?;
        }
        launch(k, inplace)?;
        let eager_bits =
            context_projection_bits(&expected, &read(if inplace { &input } else { &output })?)?;
        if inplace {
            d.stream.memcpy_htod(&initial, &mut input)?;
        }
        let graph = capture(k, inplace)?;
        let nodes = producer_graph_resources(&graph)?;
        let expected_name = if modulation == 0 {
            "layer_norm_silu_f16"
        } else {
            "layer_norm_modulate_silu_f16"
        };
        ensure!(
            nodes.len() == 1
                && nodes[0]["function"] == expected_name
                && nodes[0]["block"] == serde_json::json!([256, 1, 1])
                && nodes[0]["grid"] == serde_json::json!([rows, 1, 1])
                && nodes[0]["local_bytes"] == 0,
            "norm SiLU launch/resource failure"
        );
        graph.launch()?;
        let graph_bits =
            context_projection_bits(&expected, &read(if inplace { &input } else { &output })?)?;
        defects += usize::from(eager_bits != 0 || graph_bits != 0);
        println!(
            "F16_NORM_SILU_CELL shape={shape:?} modulated={} inplace={inplace} eager_bits={eager_bits} graph_bits={graph_bits} old_repeat_bits={repeat_bits} old_graph_bits={reference_graph_bits} threshold_bits=0 old_resources={} new_resources={}",
            modulation != 0,
            serde_json::to_string(&reference_nodes)?,
            serde_json::to_string(&nodes)?
        );
    }
    Ok(defects)
}

#[cfg(feature = "cuda")]
fn norm_silu_round_control(d: &Device, k: &mut Kernels) -> Result<bool> {
    let (rows, width) = (33usize, 256usize);
    let count = rows * width;
    let initial = (0..count)
        .map(|i| f16::from_f32(((i * 37 % 65521) as f32 - 32760.0) / 16381.0))
        .collect::<Vec<_>>();
    let input = d.stream.clone_htod(&initial)?;
    let correct = d.stream.alloc_zeros::<f16>(count)?;
    let candidate = d.stream.alloc_zeros::<f16>(count)?;
    let mutant = d.stream.alloc_zeros::<f16>(count)?;
    let full = d.stream.alloc_zeros::<f32>(count)?;
    k.norm_silu_reference = true;
    k.norm_silu(
        d,
        ptr(&input, d),
        ptr(&correct, d),
        [rows, width],
        [0, 0],
        0,
    )?;
    k.norm_silu_reference = false;
    k.norm_silu(
        d,
        ptr(&input, d),
        ptr(&candidate, d),
        [rows, width],
        [0, 0],
        0,
    )?;
    let norm = cubin::module(&d.ctx, "q38_common")?.load_function("q38_layer_norm_f16_to_f32")?;
    unsafe {
        d.stream
            .launch_builder(&norm)
            .arg(&input)
            .arg(&0u64)
            .arg(&0u64)
            .arg(&full)
            .arg(&(rows as u32))
            .arg(&1u32)
            .arg(&(width as u32))
            .arg(&(width as u64))
            .arg(&0u64)
            .arg(&1u64)
            .arg(&(width as u64))
            .arg(&0u64)
            .arg(&1u64)
            .arg(&1e-6f32)
            .launch(grid(rows, 256))?;
        d.stream
            .launch_builder(&k.silu)
            .arg(&full)
            .arg(&0u64)
            .arg(&full)
            .arg(&(count as u32))
            .arg(&(width as u32))
            .launch(flat(count))?;
    }
    k.cast(d, ptr(&full, d), ptr(&mutant, d), count)?;
    let expected = d.stream.clone_dtoh(&correct)?;
    let positive_bits = context_projection_bits(&expected, &d.stream.clone_dtoh(&candidate)?)?;
    let mutant_bits = context_projection_bits(&expected, &d.stream.clone_dtoh(&mutant)?)?;
    let valid = positive_bits == 0 && mutant_bits > 0;
    println!(
        "{} F16_NORM_SILU_ROUND_CONTROL rows={rows} width={width} omitted=normalized_f16_round positive_bits={positive_bits} mutant_bits={mutant_bits} threshold_bits=0",
        if valid { "PASS" } else { "DEFECT" }
    );
    Ok(valid)
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "requires admitted CUDA"]
fn hi3d_io_preparation_identity_gpu() -> Result<()> {
    let fixture: Value = serde_json::from_slice(&std::fs::read(
        env_path("FF_F16_QKV_FIXTURES")?.join("qkv.json"),
    )?)?;
    for (owner, component) in ["transformer_512", "transformer_1024"]
        .into_iter()
        .enumerate()
    {
        let config = &fixture["models"][owner]["config"];
        ensure!(
            fixture["models"][owner]["component"] == component
                && config["model_channels"] == 2112
                && config["num_heads"] == 22
                && config["num_blocks"] == 24
                && config["io_block_channels"] == serde_json::json!([256]),
            "IO preparation published geometry differs"
        );
    }
    for (rung, n, p, expected) in [
        (512, 11295, 2548, 83),
        (1024, 57439, 13019, 89),
        (1536, 99928, 22775, 91),
    ] {
        let forwards = heun_schedule(n, 25)?
            .iter()
            .flat_map(|&(time, next)| [time, next])
            .map(|t| {
                1 + usize::from(
                    if t >= 1.0 {
                        4.0
                    } else if t >= 0.7 {
                        10.0 * t * t
                    } else {
                        1.0
                    } != 1.0,
                )
            })
            .sum::<usize>();
        ensure!(
            forwards == expected,
            "IO preparation schedule count differs"
        );
        println!(
            "F16_IO_PREPARATION_COUNTED rung={rung} rows={n} parents={p} forwards={forwards} concat_net_B={} norm_boundary_B={} removed_launches={} timing=false",
            4 * forwards * p * 4224,
            4 * forwards * n * 256,
            2 * forwards
        );
    }
    let d = Device::new(0)?;
    let mut cells = 0;
    let mut defects = 0;
    for (rows, parents) in [
        (1, 1),
        (3, 2),
        (31, 7),
        (33, 11),
        (257, 31),
        (11295, 2548),
        (57439, 13019),
        (99928, 22775),
    ] {
        defects += io_concat_case(&d, [rows, parents], [2112, 2112], rows == 33)?;
        defects += io_norm_upcast_case(&d, rows, rows == 33)?;
        cells += 2;
    }
    for widths in [[1, 3], [31, 33], [256, 257]] {
        defects += io_concat_case(&d, [33, 11], widths, false)?;
        cells += 1;
    }
    println!(
        "F16_IO_PREPARATION_RESULT cells={cells} controls=2 defects={defects} threshold_bits=0 timing=false"
    );
    ensure!(
        cells == 19 && defects == 0,
        "IO preparation candidate defects"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn io_preparation_compare(
    d: &Device,
    name: &str,
    launch: impl Fn(bool, bool) -> Result<()>,
    reset: impl Fn() -> Result<()>,
    read: impl Fn() -> Result<Vec<u32>>,
    control: bool,
) -> Result<usize> {
    use cudarc::driver::sys;
    let differing_bits = |a: &[u32], b: &[u32]| -> Result<u64> {
        ensure!(a.len() == b.len(), "IO comparison extent differs");
        Ok(a.iter()
            .zip(b)
            .map(|(a, b)| u64::from((a ^ b).count_ones()))
            .sum())
    };
    let capture = |reference| -> Result<cudarc::driver::CudaGraph> {
        reset()?;
        d.finish_upload()?;
        d.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let result = launch(reference, false);
        let graph = d.stream.end_capture(sys::CUgraphInstantiate_flags(0));
        result?;
        graph?.context("IO preparation graph missing")
    };
    reset()?;
    launch(true, false)?;
    let expected = read()?;
    reset()?;
    launch(true, false)?;
    let repeat_bits = differing_bits(&expected, &read()?)?;
    let graph = capture(true)?;
    let old_resources = producer_graph_resources(&graph)?;
    let old_names = old_resources
        .iter()
        .map(|v| {
            v["function"]
                .as_str()
                .context("IO reference has nonkernel node")
        })
        .collect::<Result<BTreeSet<_>>>()?;
    let required = if name == "indexed_concat_rows_f16" {
        BTreeSet::from(["concat_rows_f16", "sparse_index_rows_f16"])
    } else {
        BTreeSet::from(["q38_layer_norm_f16_fma", "vision_upcast_f16_to_f32"])
    };
    ensure!(
        old_resources.len() == 2 && old_names == required,
        "IO reference kernels differ"
    );
    graph.launch()?;
    let old_graph_bits = differing_bits(&expected, &read()?)?;
    ensure!(
        repeat_bits == 0 && old_graph_bits == 0,
        "IO reference noise"
    );
    reset()?;
    launch(false, false)?;
    let eager_bits = differing_bits(&expected, &read()?)?;
    let graph = capture(false)?;
    let resources = producer_graph_resources(&graph)?;
    ensure!(
        resources.len() == 1
            && resources[0]["function"] == name
            && resources[0]["block"] == serde_json::json!([256, 1, 1])
            && resources[0]["local_bytes"] == 0,
        "IO preparation kernel/resource failure"
    );
    graph.launch()?;
    let graph_bits = differing_bits(&expected, &read()?)?;
    let mut defects = usize::from(eager_bits != 0 || graph_bits != 0);
    println!(
        "F16_IO_PREPARATION_CELL kernel={name} eager_bits={eager_bits} graph_bits={graph_bits} old_repeat_bits={repeat_bits} old_graph_bits={old_graph_bits} threshold_bits=0 old_resources={} new_resources={}",
        serde_json::to_string(&old_resources)?,
        serde_json::to_string(&resources)?
    );
    if control {
        reset()?;
        launch(false, true)?;
        let mutant_bits = differing_bits(&expected, &read()?)?;
        println!(
            "{} F16_IO_PREPARATION_CONTROL kernel={name} positive_bits={eager_bits} mutant_bits={mutant_bits} threshold_bits=0",
            if eager_bits == 0 && mutant_bits > 0 {
                "PASS"
            } else {
                "DEFECT"
            }
        );
        defects += usize::from(mutant_bits == 0);
    }
    Ok(defects)
}

#[cfg(feature = "cuda")]
fn io_concat_case(
    d: &Device,
    shape: [usize; 2],
    widths: [usize; 2],
    control: bool,
) -> Result<usize> {
    let [rows, parents] = shape;
    let [first_width, second_width] = widths;
    let width = first_width + second_width;
    let pattern = |count, seed| {
        (0..count)
            .map(|i| match i % 127 {
                0 => f16::from_bits(1 + (i % 31) as u16),
                1 => f16::from_bits(if (i + seed) & 1 == 0 { 0 } else { 0x8000 }),
                _ => f16::from_f32((((i * 37 + seed) % 65521) as f32 - 32760.0) / 16381.0),
            })
            .collect::<Vec<_>>()
    };
    let first = d.stream.clone_htod(&pattern(parents * first_width, 131))?;
    let second = d.stream.clone_htod(&pattern(parents * second_width, 997))?;
    let indices = (0..rows)
        .map(|r| match r % 5 {
            0 => 0,
            1 => parents - 1,
            _ => (r * 37) % parents,
        } as u32)
        .collect::<Vec<_>>();
    let inverse = d.stream.clone_htod(&indices)?;
    let mut wrong = indices;
    if control {
        ensure!(parents > 1, "parent control requires two parents");
        wrong[rows / 2] = (wrong[rows / 2] + 1) % parents as u32;
    }
    let wrong = d.stream.clone_htod(&wrong)?;
    let temporary = d.stream.alloc_zeros::<f16>(parents * width)?;
    let sentinel = f16::from_f32(-123.0);
    let initial_output = vec![sentinel; rows * width + 16];
    let output = std::cell::RefCell::new(d.stream.clone_htod(&initial_output)?);
    let out = ptr(&output.borrow(), d) + 16;
    let reset = || -> Result<()> {
        d.stream
            .memcpy_htod(&initial_output, &mut *output.borrow_mut())?;
        Ok(())
    };
    let module = cubin::module(&d.ctx, "vision_ops")?;
    let concatenate = module.load_function("concat_rows_f16")?;
    let index = module.load_function("sparse_index_rows_f16")?;
    let fused = module.load_function("indexed_concat_rows_f16")?;
    let launch = |reference, mutant| -> Result<()> {
        unsafe {
            if reference {
                d.stream
                    .launch_builder(&concatenate)
                    .arg(&first)
                    .arg(&second)
                    .arg(&temporary)
                    .arg(&u32::try_from(parents)?)
                    .arg(&u32::try_from(first_width)?)
                    .arg(&u32::try_from(second_width)?)
                    .launch(flat(parents * width))?;
                d.stream
                    .launch_builder(&index)
                    .arg(&temporary)
                    .arg(&inverse)
                    .arg(&out)
                    .arg(&u32::try_from(rows)?)
                    .arg(&u32::try_from(width)?)
                    .launch(flat(rows * width))?;
            } else {
                d.stream
                    .launch_builder(&fused)
                    .arg(&first)
                    .arg(&second)
                    .arg(if mutant { &wrong } else { &inverse })
                    .arg(&out)
                    .arg(&u32::try_from(rows)?)
                    .arg(&u32::try_from(parents)?)
                    .arg(&u32::try_from(first_width)?)
                    .arg(&u32::try_from(second_width)?)
                    .launch(flat(rows * width))?;
            }
        }
        Ok(())
    };
    let read = || -> Result<Vec<u32>> {
        let values = d.stream.clone_dtoh(&*output.borrow())?;
        ensure!(
            values[..8]
                .iter()
                .chain(&values[8 + rows * width..])
                .all(|&v| v == sentinel)
                && values.iter().all(|v| v.is_finite()),
            "concat guard/nonfinite failure"
        );
        Ok(values.iter().map(|v| u32::from(v.to_bits())).collect())
    };
    println!(
        "F16_IO_PREPARATION_SHAPE operation=indexed_concat rows={rows} parents={parents} widths={widths:?} layout=F16[R,C] control={control}"
    );
    io_preparation_compare(d, "indexed_concat_rows_f16", launch, reset, read, control)
}

#[cfg(feature = "cuda")]
fn io_norm_upcast_case(d: &Device, rows: usize, control: bool) -> Result<usize> {
    let width = 256;
    let count = rows * width;
    let initial = (0..count)
        .map(|i| f16::from_f32(((i * 37 % 65521) as f32 - 32760.0) / 16381.0))
        .collect::<Vec<_>>();
    let input = d.stream.clone_htod(&initial)?;
    let temporary = d.stream.alloc_zeros::<f16>(count)?;
    let sentinel = -123.0f32;
    let initial_output = vec![sentinel; count + 16];
    let output = std::cell::RefCell::new(d.stream.clone_htod(&initial_output)?);
    let out = ptr(&output.borrow(), d) + 32;
    let reset = || -> Result<()> {
        d.stream
            .memcpy_htod(&initial_output, &mut *output.borrow_mut())?;
        Ok(())
    };
    let q = cubin::module(&d.ctx, "q38_common")?;
    let norm = q.load_function("q38_layer_norm_f16_fma")?;
    let upcast = cubin::module(&d.ctx, "vision_ops")?.load_function("vision_upcast_f16_to_f32")?;
    let fused = q.load_function("layer_norm_f16_round_to_f32")?;
    let unrounded = q.load_function("q38_layer_norm_f16_to_f32")?;
    let launch = |reference, mutant| -> Result<()> {
        unsafe {
            if reference || mutant {
                let destination = if reference { ptr(&temporary, d) } else { out };
                d.stream
                    .launch_builder(if reference { &norm } else { &unrounded })
                    .arg(&input)
                    .arg(&0u64)
                    .arg(&0u64)
                    .arg(&destination)
                    .arg(&u32::try_from(rows)?)
                    .arg(&1u32)
                    .arg(&(width as u32))
                    .arg(&(width as u64))
                    .arg(&0u64)
                    .arg(&1u64)
                    .arg(&(width as u64))
                    .arg(&0u64)
                    .arg(&1u64)
                    .arg(&1e-5f32)
                    .launch(grid(rows, 256))?;
                if reference {
                    d.stream
                        .launch_builder(&upcast)
                        .arg(&temporary)
                        .arg(&out)
                        .arg(&u32::try_from(count)?)
                        .launch(flat(count))?;
                }
            } else {
                d.stream
                    .launch_builder(&fused)
                    .arg(&input)
                    .arg(&out)
                    .arg(&u32::try_from(rows)?)
                    .arg(&(width as u32))
                    .arg(&1e-5f32)
                    .launch(grid(rows, 256))?;
            }
        }
        Ok(())
    };
    let read = || -> Result<Vec<u32>> {
        let values = d.stream.clone_dtoh(&*output.borrow())?;
        ensure!(
            values[..8]
                .iter()
                .chain(&values[8 + count..])
                .all(|&v| v == sentinel)
                && values.iter().all(|v| v.is_finite()),
            "norm upcast guard/nonfinite failure"
        );
        Ok(values.iter().map(|v| v.to_bits()).collect())
    };
    println!(
        "F16_IO_PREPARATION_SHAPE operation=norm_upcast rows={rows} width={width} layout=F16[R,C] control={control}"
    );
    io_preparation_compare(
        d,
        "layer_norm_f16_round_to_f32",
        launch,
        reset,
        read,
        control,
    )
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "requires admitted CUDA and FF_F16_ROW_NORM_FIXTURES"]
fn hi3d_row_norm_identity_gpu() -> Result<()> {
    use cudarc::driver::sys::{self, CUfunction_attribute as F};
    let fixture: Value = serde_json::from_slice(&std::fs::read(
        env_path("FF_F16_ROW_NORM_FIXTURES")?.join("rows.json"),
    )?)?;
    let models = fixture["models"]
        .as_array()
        .context("row model inputs missing")?;
    ensure!(models.len() == 2, "row fixture requires both models");
    let device = Device::new(0)?;
    let mut defects = 0;
    let mut cells = 0;
    let mut controls = 0;
    for (component, model) in ["transformer_512", "transformer_1024"]
        .into_iter()
        .zip(models)
    {
        ensure!(model["component"] == component, "row fixture model differs");
        let spec: crate::pixal3d::Hi3DFlowSpec = serde_json::from_value(model["config"].clone())?;
        ensure!(
            spec.model_channels == 2112 && spec.num_heads == 22 && spec.num_blocks == 24,
            "row fusion published geometry differs"
        );
        let kernels = Kernels::load::<f16>(&device, &spec.flow_spec())?;
        let functions = kernels.row_norm.as_ref().context("row kernels missing")?;
        let old_warps = kernels
            .norm
            .occupancy_max_active_blocks_per_multiprocessor(256, 0, None)?
            * 8;
        for (site, kernel) in functions.iter().enumerate() {
            let local = kernel.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
            let shared = kernel.get_attribute(F::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?;
            let blocks = kernel.occupancy_max_active_blocks_per_multiprocessor(256, 0, None)?;
            ensure!(
                local == 0 && blocks * 8 >= old_warps,
                "row fusion resource defect"
            );
            println!(
                "F16_ROW_NORM_RESOURCE site={site} registers={} local_bytes={local} shared_bytes={shared} active_blocks={blocks} active_warps={} old_ln_warps={old_warps}",
                kernel.get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)?,
                blocks * 8
            );
        }
        let blocks = model["blocks"]
            .as_array()
            .context("row fixture blocks missing")?;
        ensure!(
            blocks.len() == 2,
            "row fixture requires first and last block"
        );
        for (block, input) in [0, 23].into_iter().zip(blocks) {
            ensure!(input["index"] == block, "row fixture block differs");
            let parameter = |name: &str, shape: &[usize]| -> Result<CudaSlice<f32>> {
                ensure!(
                    input[name]["shape"] == serde_json::json!(shape),
                    "row fusion parameter shape differs"
                );
                let values = input[name]["values"]
                    .as_array()
                    .context("row parameters missing")?
                    .iter()
                    .map(|v| Ok(v.as_f64().context("row parameter nonnumeric")? as f32))
                    .collect::<Result<Vec<_>>>()?;
                ensure!(
                    values.len() == shape.iter().product::<usize>(),
                    "row parameter extent differs"
                );
                ensure!(
                    values.iter().all(|v| v.is_finite()),
                    "nonfinite row parameters"
                );
                Ok(device.stream.clone_htod(&values)?)
            };
            let modulation = parameter("modulation", &[1, 12672])?;
            let weight = parameter("norm2.weight", &[2112])?;
            let bias = parameter("norm2.bias", &[2112])?;
            for rows in [1usize, 3, 31, 33, 2548, 13019, 22775] {
                let count = rows * 2112;
                let hidden = (0..count)
                    .map(|i| match i % 101 {
                        0 => f16::from_bits(1 + (i % 31) as u16),
                        1 => f16::from_bits(if i & 1 == 0 { 0 } else { 0x8000 }),
                        _ => f16::from_f32(((i * 37 % 97) as f32 - 48.0) / 31.0),
                    })
                    .collect::<Vec<_>>();
                let projected = (0..count)
                    .map(|i| f16::from_f32(((i * 23 % 97) as f32 - 48.0) / 53.0))
                    .collect::<Vec<_>>();
                let delta = device.stream.clone_htod(&projected)?;
                let row_index = device.stream.alloc_zeros::<u32>(rows)?;
                let sentinel = f16::from_f32(-123.0);
                let row_modulate = |values: u64, part: usize| -> Result<()> {
                    let shift = ptr(&modulation, &device) + (part * 2112 * 4) as u64;
                    let scale = shift + (2112 * 4) as u64;
                    unsafe {
                        device
                            .stream
                            .launch_builder(&kernels.modulate)
                            .arg(&values)
                            .arg(&shift)
                            .arg(&scale)
                            .arg(&row_index)
                            .arg(&values)
                            .arg(&(rows as i32))
                            .arg(&2112i32)
                            .arg(&(6u64 * 2112))
                            .arg(&1u32)
                            .launch(crate::backend::gpu::LaunchConfig {
                                grid_dim: (rows as u32, 9, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                    }
                    Ok(())
                };
                for site in 0..3 {
                    let mut initial = hidden.clone();
                    initial.extend([sentinel; 8]);
                    let expected_hidden = device.stream.clone_htod(&initial)?;
                    let mut actual_hidden = device.stream.clone_htod(&initial)?;
                    let expected = device.stream.clone_htod(&vec![sentinel; count + 8])?;
                    let actual = device.stream.clone_htod(&vec![sentinel; count + 8])?;
                    let hp = ptr(&expected_hidden, &device);
                    let output = ptr(&expected, &device);
                    if site == 1 {
                        let gate = ptr(&modulation, &device) + (2 * 2112 * 4) as u64;
                        unsafe {
                            device
                                .stream
                                .launch_builder(&kernels.gated)
                                .arg(&hp)
                                .arg(&delta)
                                .arg(&gate)
                                .arg(&row_index)
                                .arg(&(rows as i32))
                                .arg(&2112i32)
                                .arg(&(6u64 * 2112))
                                .arg(&1u32)
                                .launch(crate::backend::gpu::LaunchConfig {
                                    grid_dim: (rows as u32, 9, 1),
                                    block_dim: (256, 1, 1),
                                    shared_mem_bytes: 0,
                                })?;
                        }
                    } else if site == 2 {
                        kernels.residual(&device, hp, ptr(&delta, &device), count)?;
                    }
                    let affine = if site == 1 {
                        [ptr(&weight, &device), ptr(&bias, &device)]
                    } else {
                        [0, 0]
                    };
                    kernels.norm(&device, hp, output, [rows, 2112], affine, (1e-6, false))?;
                    if site != 1 {
                        row_modulate(output, if site == 0 { 0 } else { 3 })?;
                    }
                    let part = [0, 2, 3][site];
                    let inputs = [
                        ptr(&actual_hidden, &device),
                        ptr(&delta, &device),
                        ptr(&modulation, &device) + (part * 2112 * 4) as u64,
                        affine[0],
                        affine[1],
                    ];
                    let out = ptr(&actual, &device);
                    kernels.prepare_row_norm(&device, inputs, out, [rows, 2112], site)?;
                    let reference = [
                        device.stream.clone_dtoh(&expected_hidden)?,
                        device.stream.clone_dtoh(&expected)?,
                    ];
                    let eager = [
                        device.stream.clone_dtoh(&actual_hidden)?,
                        device.stream.clone_dtoh(&actual)?,
                    ];
                    ensure!(
                        reference
                            .iter()
                            .chain(&eager)
                            .all(|v| v[..count].iter().all(|x| x.is_finite())
                                && v[count..].iter().all(|&x| x == sentinel)),
                        "row fusion finite/guard failure"
                    );
                    let bits = |a: &[f16], b: &[f16]| -> u64 {
                        a.iter()
                            .zip(b)
                            .map(|(x, y)| u64::from((x.to_bits() ^ y.to_bits()).count_ones()))
                            .sum()
                    };
                    let hidden_bits = bits(&reference[0], &eager[0]);
                    let norm_bits = bits(&reference[1], &eager[1]);
                    device.stream.memcpy_htod(&initial, &mut actual_hidden)?;
                    device.stream.begin_capture(
                        sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                    )?;
                    kernels.prepare_row_norm(&device, inputs, out, [rows, 2112], site)?;
                    let graph = device
                        .stream
                        .end_capture(sys::CUgraphInstantiate_flags(0))?
                        .context("row graph missing")?;
                    let mut nodes = 0;
                    unsafe {
                        sys::cuGraphGetNodes(graph.cu_graph(), std::ptr::null_mut(), &mut nodes)
                            .result()?;
                    }
                    ensure!(nodes == 1, "row fusion graph must contain one kernel");
                    let mut node = std::ptr::null_mut();
                    let mut params = std::mem::MaybeUninit::uninit();
                    unsafe {
                        sys::cuGraphGetNodes(graph.cu_graph(), &mut node, &mut nodes).result()?;
                        sys::cuGraphKernelNodeGetParams_v2(node, params.as_mut_ptr()).result()?;
                        ensure!(
                            params.assume_init().func == functions[site].cu_function(),
                            "wrong row fusion kernel"
                        );
                    }
                    graph.launch()?;
                    let captured = [
                        device.stream.clone_dtoh(&actual_hidden)?,
                        device.stream.clone_dtoh(&actual)?,
                    ];
                    ensure!(
                        captured
                            .iter()
                            .all(|v| v[..count].iter().all(|x| x.is_finite())
                                && v[count..].iter().all(|&x| x == sentinel)),
                        "row graph finite/guard failure"
                    );
                    let graph_bits =
                        bits(&reference[0], &captured[0]) + bits(&reference[1], &captured[1]);
                    let valid = hidden_bits == 0 && norm_bits == 0 && graph_bits == 0;
                    defects += usize::from(!valid);
                    println!(
                        "{} F16_ROW_NORM_IDENTITY component={component} block={block} rows={rows} site={site} hidden_bits={hidden_bits} norm_bits={norm_bits} graph_bits={graph_bits} nodes={nodes} threshold_bits=0",
                        if valid { "PASS" } else { "DEFECT" }
                    );
                    if controls == 0 && rows == 33 && site == 2 {
                        let unrounded = hidden
                            .iter()
                            .zip(&projected)
                            .map(|(a, b)| a.to_f32() + b.to_f32())
                            .collect::<Vec<_>>();
                        let unrounded = device.stream.clone_htod(&unrounded)?;
                        let normalized = device.stream.alloc_zeros::<f32>(count)?;
                        kernels.norm(
                            &device,
                            ptr(&unrounded, &device),
                            ptr(&normalized, &device),
                            [rows, 2112],
                            [0, 0],
                            (1e-6, true),
                        )?;
                        kernels.cast(&device, ptr(&normalized, &device), out, count)?;
                        row_modulate(out, 3)?;
                        let mutant = device.stream.clone_dtoh(&actual)?;
                        let changed = bits(&reference[1][..count], &mutant[..count]);
                        ensure!(
                            mutant[..count].iter().all(|x| x.is_finite()),
                            "nonfinite rounding control"
                        );
                        defects += usize::from(changed == 0);
                        println!(
                            "{} F16_ROW_NORM_ROUND_CONTROL omitted_hidden_round=true differing_bits={changed}",
                            if changed > 0 { "PASS" } else { "DEFECT" }
                        );
                        controls += 1;
                    }
                    cells += 1;
                }
            }
        }
    }
    println!(
        "F16_ROW_NORM_RESULT cells={cells} controls={controls} defects={defects} threshold_bits=0 eager_graph=true"
    );
    ensure!(
        cells == 84 && controls == 1 && defects == 0,
        "row fusion candidate defects"
    );
    Ok(())
}

fn flow_padded_identity(
    flow: &mut Flow<f16>,
    input: &CudaSlice<f32>,
    condition: &Conditioning<f16>,
    output: &mut CudaSlice<f32>,
    defects: &mut usize,
) -> Result<()> {
    let compact = flow.device.stream.clone_dtoh(output)?;
    flow_norm_silu_identity(flow, input, condition, output, &compact, defects)?;
    flow_gather_identity(flow, input, condition, output, &compact, defects)?;
    flow_attention_identity(flow, input, condition, output, &compact, defects)?;
    flow.flash.set_f16_reference(2)?;
    let CrossAttention::F16(cross) = &mut flow.cross else {
        anyhow::bail!("F16 cross binding missing");
    };
    cross.set_f16_reference(2)?;
    flow.forward(input, 0, condition, output)?;
    let padded = flow.device.stream.clone_dtoh(output)?;
    flow.flash.set_f16_reference(0)?;
    let CrossAttention::F16(cross) = &mut flow.cross else {
        anyhow::bail!("F16 cross binding missing");
    };
    cross.set_f16_reference(0)?;
    let bits: u64 = compact
        .iter()
        .zip(&padded)
        .map(|(a, b)| u64::from((a.to_bits() ^ b.to_bits()).count_ones()))
        .sum();
    println!(
        "N5_F16_D96_FLOW_IDENTITY {} rows={} output_bits={bits} blocks={} self_cross=true",
        if bits == 0 { "PASS" } else { "DEFECT" },
        flow.rows,
        flow.blocks.len()
    );
    *defects += usize::from(bits != 0);
    flow.kernels.qkv_reference = true;
    flow.forward(input, 0, condition, output)?;
    flow.kernels.qkv_reference = false;
    let separate = flow.device.stream.clone_dtoh(output)?;
    let bits: u64 = compact
        .iter()
        .zip(&separate)
        .map(|(a, b)| u64::from((a.to_bits() ^ b.to_bits()).count_ones()))
        .sum();
    println!(
        "N5_F16_QKV_FLOW_IDENTITY {} rows={} output_bits={bits} blocks={} threshold_bits=0",
        if bits == 0 { "PASS" } else { "DEFECT" },
        flow.rows,
        flow.blocks.len()
    );
    *defects += usize::from(bits != 0);
    flow.kernels.row_norm_reference = true;
    flow.forward(input, 0, condition, output)?;
    flow.kernels.row_norm_reference = false;
    let separate = flow.device.stream.clone_dtoh(output)?;
    let bits: u64 = compact
        .iter()
        .zip(&separate)
        .map(|(a, b)| u64::from((a.to_bits() ^ b.to_bits()).count_ones()))
        .sum();
    println!(
        "N5_F16_ROW_NORM_FLOW_IDENTITY {} rows={} output_bits={bits} blocks={} threshold_bits=0",
        if bits == 0 { "PASS" } else { "DEFECT" },
        flow.rows,
        flow.blocks.len()
    );
    *defects += usize::from(bits != 0);
    flow_context_identity(flow, input, condition, output, &compact, defects)?;
    flow_bias_identity(flow, input, condition, output, &compact, defects)
}

pub(super) fn flow_norm_silu_identity(
    flow: &mut Flow<f16>,
    input: &CudaSlice<f32>,
    condition: &Conditioning<f16>,
    output: &mut CudaSlice<f32>,
    compact: &[f32],
    defects: &mut usize,
) -> Result<()> {
    flow.kernels.norm_silu_reference = true;
    let result = flow.forward(input, 0, condition, output);
    flow.kernels.norm_silu_reference = false;
    result?;
    let separate = flow.device.stream.clone_dtoh(output)?;
    ensure!(
        compact.len() == separate.len() && compact.iter().chain(&separate).all(|x| x.is_finite()),
        "nonfinite norm SiLU velocity comparison"
    );
    let bits: u64 = compact
        .iter()
        .zip(&separate)
        .map(|(a, b)| u64::from((a.to_bits() ^ b.to_bits()).count_ones()))
        .sum();
    println!(
        "N5_F16_NORM_SILU_FLOW_IDENTITY {} rows={} output_bits={bits} blocks={} threshold_bits=0",
        if bits == 0 { "PASS" } else { "DEFECT" },
        flow.rows,
        flow.blocks.len()
    );
    *defects += usize::from(bits != 0);
    flow_io_preparation_identity(flow, input, condition, output, compact, defects)
}

pub(super) fn flow_io_preparation_identity(
    flow: &mut Flow<f16>,
    input: &CudaSlice<f32>,
    condition: &Conditioning<f16>,
    output: &mut CudaSlice<f32>,
    compact: &[f32],
    defects: &mut usize,
) -> Result<()> {
    flow.io
        .as_mut()
        .context("sparse flow IO missing")?
        .preparation_reference = true;
    let result = flow.forward(input, 0, condition, output);
    flow.io
        .as_mut()
        .context("sparse flow IO missing")?
        .preparation_reference = false;
    result?;
    let separate = flow.device.stream.clone_dtoh(output)?;
    ensure!(
        compact.len() == separate.len() && compact.iter().chain(&separate).all(|x| x.is_finite()),
        "nonfinite IO preparation velocity comparison"
    );
    let bits: u64 = compact
        .iter()
        .zip(&separate)
        .map(|(a, b)| u64::from((a.to_bits() ^ b.to_bits()).count_ones()))
        .sum();
    println!(
        "N5_F16_IO_PREPARATION_FLOW_IDENTITY {} rows={} output_bits={bits} blocks={} threshold_bits=0",
        if bits == 0 { "PASS" } else { "DEFECT" },
        flow.rows,
        flow.blocks.len()
    );
    *defects += usize::from(bits != 0);
    Ok(())
}

pub(super) fn flow_gather_identity(
    flow: &mut Flow<f16>,
    input: &CudaSlice<f32>,
    condition: &Conditioning<f16>,
    output: &mut CudaSlice<f32>,
    compact: &[f32],
    defects: &mut usize,
) -> Result<()> {
    let io = flow.io.as_mut().context("sparse flow IO missing")?;
    for block in &mut io.blocks {
        for conv in &mut block.conv {
            conv.set_gather_reference(true)?;
        }
    }
    let result = flow.forward(input, 0, condition, output);
    for block in &mut flow.io.as_mut().context("sparse flow IO missing")?.blocks {
        for conv in &mut block.conv {
            conv.set_gather_reference(false)?;
        }
    }
    result?;
    let separate = flow.device.stream.clone_dtoh(output)?;
    ensure!(
        compact.len() == separate.len() && compact.iter().chain(&separate).all(|x| x.is_finite()),
        "nonfinite vector gather velocity comparison"
    );
    let bits: u64 = compact
        .iter()
        .zip(&separate)
        .map(|(a, b)| u64::from((a.to_bits() ^ b.to_bits()).count_ones()))
        .sum();
    println!(
        "N5_F16_VECTOR_GATHER_FLOW_IDENTITY {} rows={} output_bits={bits} blocks={} cached={} threshold_bits=0",
        if bits == 0 { "PASS" } else { "DEFECT" },
        flow.rows,
        flow.blocks.len(),
        flow.context_cache.is_some()
    );
    *defects += usize::from(bits != 0);
    flow.device.stream.memcpy_htod(compact, output)?;
    Ok(())
}

pub(super) fn flow_attention_identity(
    flow: &mut Flow<f16>,
    input: &CudaSlice<f32>,
    condition: &Conditioning<f16>,
    output: &mut CudaSlice<f32>,
    compact: &[f32],
    defects: &mut usize,
) -> Result<()> {
    flow.flash.set_f16_reference(1)?;
    let CrossAttention::F16(cross) = &mut flow.cross else {
        anyhow::bail!("F16 cross binding missing");
    };
    cross.set_f16_reference(1)?;
    let result = flow.forward(input, 0, condition, output);
    flow.flash.set_f16_reference(0)?;
    let CrossAttention::F16(cross) = &mut flow.cross else {
        anyhow::bail!("F16 cross binding missing");
    };
    cross.set_f16_reference(0)?;
    result?;
    let original = flow.device.stream.clone_dtoh(output)?;
    ensure!(
        compact.len() == original.len() && compact.iter().chain(&original).all(|x| x.is_finite()),
        "non-finite Q reuse velocity comparison"
    );
    let bits: u64 = compact
        .iter()
        .zip(&original)
        .map(|(a, b)| u64::from((a.to_bits() ^ b.to_bits()).count_ones()))
        .sum();
    println!(
        "N5_F16_Q_REUSE_FLOW_IDENTITY {} rows={} output_bits={bits} blocks={} cached={} threshold_bits=0",
        if bits == 0 { "PASS" } else { "DEFECT" },
        flow.rows,
        flow.blocks.len(),
        flow.context_cache.is_some()
    );
    *defects += usize::from(bits != 0);
    flow.device.stream.memcpy_htod(compact, output)?;
    Ok(())
}

pub(super) fn flow_bias_identity(
    flow: &mut Flow<f16>,
    input: &CudaSlice<f32>,
    condition: &Conditioning<f16>,
    output: &mut CudaSlice<f32>,
    compact: &[f32],
    defects: &mut usize,
) -> Result<()> {
    flow.kernels.bias_reference = true;
    let result = flow.forward(input, 0, condition, output);
    flow.kernels.bias_reference = false;
    result?;
    let original = flow.device.stream.clone_dtoh(output)?;
    ensure!(
        compact.len() == original.len() && compact.iter().chain(&original).all(|x| x.is_finite()),
        "non-finite producer bias velocity comparison"
    );
    let bits: u64 = compact
        .iter()
        .zip(&original)
        .map(|(a, b)| u64::from((a.to_bits() ^ b.to_bits()).count_ones()))
        .sum();
    println!(
        "N5_F16_PRODUCER_BIAS_FLOW_IDENTITY {} rows={} output_bits={bits} blocks={} cached={} threshold_bits=0",
        if bits == 0 { "PASS" } else { "DEFECT" },
        flow.rows,
        flow.blocks.len(),
        flow.context_cache.is_some()
    );
    *defects += usize::from(bits != 0);
    flow.device.stream.memcpy_htod(compact, output)?;
    Ok(())
}

pub(super) fn flow_context_identity(
    flow: &mut Flow<f16>,
    input: &CudaSlice<f32>,
    condition: &Conditioning<f16>,
    output: &mut CudaSlice<f32>,
    compact: &[f32],
    defects: &mut usize,
) -> Result<()> {
    let cached = flow.context_cache.is_some();
    if cached {
        let plane = 2917 * flow.spec.model_channels;
        let key = flow.device.stream.alloc_zeros(plane)?;
        let value = flow.device.stream.alloc_zeros(plane)?;
        let old_key = std::mem::replace(&mut flow.work.cross_kn, key);
        let old_value = std::mem::replace(&mut flow.work.cross_v, value);
        flow.context_reference = true;
        let result = flow.forward(input, 0, condition, output);
        flow.context_reference = false;
        flow.work.cross_kn = old_key;
        flow.work.cross_v = old_value;
        result?;
    } else {
        flow.forward(input, 0, condition, output)?;
    }
    let recomputed = flow.device.stream.clone_dtoh(output)?;
    ensure!(
        compact.iter().chain(&recomputed).all(|x| x.is_finite()),
        "non-finite context velocity comparison"
    );
    let bits: u64 = compact
        .iter()
        .zip(&recomputed)
        .map(|(a, b)| u64::from((a.to_bits() ^ b.to_bits()).count_ones()))
        .sum();
    println!(
        "N5_F16_CONTEXT_FLOW_IDENTITY {} rows={} output_bits={bits} blocks={} enabled={cached} threshold_bits=0",
        if bits == 0 { "PASS" } else { "DEFECT" },
        flow.rows,
        flow.blocks.len()
    );
    *defects += usize::from(bits != 0);
    flow.device.stream.memcpy_htod(compact, output)?;
    Ok(())
}

#[cfg(feature = "cuda")]
fn bias_pattern(index: usize, tag: usize) -> f16 {
    let mut word = ((index * 251 + tag * 4051) % 65521) as u32;
    word ^= word >> 7;
    word = word.wrapping_mul(0x9e37_79b9);
    word ^= word >> 16;
    f16::from_bits((((word >> 16) & 0x8000) | ((8 + word % 7) << 10) | ((word >> 7) & 1023)) as u16)
}

#[cfg(feature = "cuda")]
fn bias_guarded_output(d: &Device, output: &CudaSlice<f16>, count: usize) -> Result<Vec<f16>> {
    let values = d.stream.clone_dtoh(output)?;
    ensure!(
        values.len() == count + 16
            && values[..8]
                .iter()
                .chain(&values[8 + count..])
                .all(|v| *v == f16::from_f32(-123.0)),
        "F16 biased linear output guard failure"
    );
    ensure!(
        values[8..8 + count].iter().all(|v| v.is_finite()),
        "nonfinite F16 biased linear output"
    );
    Ok(values[8..8 + count].to_vec())
}

#[cfg(feature = "cuda")]
fn producer_graph_resources(graph: &cudarc::driver::CudaGraph) -> Result<Vec<Value>> {
    use cudarc::driver::sys::{self, CUfunction_attribute as A, CUgraphNodeType as N};
    let mut count = 0;
    unsafe {
        sys::cuGraphGetNodes(graph.cu_graph(), std::ptr::null_mut(), &mut count).result()?;
    }
    let mut nodes = vec![std::ptr::null_mut(); count];
    unsafe {
        sys::cuGraphGetNodes(graph.cu_graph(), nodes.as_mut_ptr(), &mut count).result()?;
    }
    let mut result = Vec::new();
    for node in nodes.into_iter().take(count) {
        unsafe {
            let mut kind = N::CU_GRAPH_NODE_TYPE_EMPTY;
            sys::cuGraphNodeGetType(node, &mut kind).result()?;
            if kind == N::CU_GRAPH_NODE_TYPE_MEMSET {
                let mut params = std::mem::MaybeUninit::uninit();
                sys::cuGraphMemsetNodeGetParams(node, params.as_mut_ptr()).result()?;
                let params = params.assume_init();
                ensure!(
                    params.dst != 0
                        && matches!(params.elementSize, 1 | 2 | 4)
                        && params.width > 0
                        && params.height > 0,
                    "vendor graph memset invalid"
                );
                result.push(serde_json::json!({"kind":"memset","phase":"vendor",
                    "value":params.value,"element_size":params.elementSize,
                    "width":params.width,"height":params.height,"pitch":params.pitch}));
                continue;
            }
            if kind != N::CU_GRAPH_NODE_TYPE_KERNEL {
                ensure!(
                    matches!(
                        kind,
                        N::CU_GRAPH_NODE_TYPE_MEM_ALLOC | N::CU_GRAPH_NODE_TYPE_MEM_FREE
                    ),
                    "producer graph unexpected node {kind:?}"
                );
                result.push(serde_json::json!({"kind":format!("{kind:?}")}));
                continue;
            }
            let mut params = std::mem::MaybeUninit::uninit();
            sys::cuGraphKernelNodeGetParams_v2(node, params.as_mut_ptr()).result()?;
            let params = params.assume_init();
            let mut function = params.func;
            if function.is_null() {
                ensure!(!params.kern.is_null(), "producer graph kernel missing");
                sys::cuKernelGetFunction(&mut function, params.kern).result()?;
            }
            let mut name = std::ptr::null();
            sys::cuFuncGetName(&mut name, function).result()?;
            ensure!(!name.is_null(), "producer graph kernel name missing");
            let name = std::ffi::CStr::from_ptr(name).to_str()?;
            let phase = match name {
                "q38_bias_fill_f16" => "bias_fill",
                "sparse_gather_f16" | "sparse_gather_bias_f16x8" => "sparse_gather",
                "layer_norm_modulate_f16"
                | "gated_add_layer_norm_f16"
                | "residual_layer_norm_modulate_f16"
                | "q38_gelu_f16"
                | "layer_norm_modulate_bias_f16"
                | "gated_add_layer_norm_bias_f16"
                | "residual_layer_norm_modulate_bias_f16"
                | "gelu_bias_fill_f16" => "producer",
                _ => "vendor",
            };
            let attribute = |key| -> Result<i32> {
                let mut value = 0;
                sys::cuFuncGetAttribute(&mut value, key, function).result()?;
                Ok(value)
            };
            let threads = params.blockDimX * params.blockDimY * params.blockDimZ;
            let mut blocks = 0;
            sys::cuOccupancyMaxActiveBlocksPerMultiprocessor(
                &mut blocks,
                function,
                threads as i32,
                params.sharedMemBytes as usize,
            )
            .result()?;
            result.push(
                serde_json::json!({"kind":"kernel","function":name,"phase":phase,
                "registers":attribute(A::CU_FUNC_ATTRIBUTE_NUM_REGS)?,
                "local_bytes":attribute(A::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?,
                "static_shared_bytes":attribute(A::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?,
                "dynamic_shared_bytes":params.sharedMemBytes,
                "grid":[params.gridDimX,params.gridDimY,params.gridDimZ],
                "block":[params.blockDimX,params.blockDimY,params.blockDimZ],
                "active_blocks":blocks,"active_warps":blocks * (threads as i32 / 32)}),
            );
        }
    }
    result.sort_by_key(Value::to_string);
    Ok(result)
}

#[cfg(feature = "cuda")]
struct ProducerCase<'a> {
    device: &'a Device,
    kernels: &'a Kernels,
    plan: ProducerBias,
    fill: &'a CudaFunction,
    site: usize,
    linear: Linear<f16>,
    initial: Vec<f16>,
    hidden: CudaSlice<f16>,
    delta: CudaSlice<f16>,
    normalized: CudaSlice<f16>,
    output: CudaSlice<f16>,
    parameters: [CudaSlice<f32>; 3],
}

#[cfg(feature = "cuda")]
impl ProducerCase<'_> {
    fn reset(&mut self) -> Result<()> {
        self.device
            .stream
            .memcpy_htod(&self.initial, &mut self.hidden)?;
        Ok(())
    }
    fn produce(&self, fused: bool) -> Result<()> {
        let d = self.device;
        let values = ptr(&self.hidden, d) + 16;
        let output = ptr(&self.output, d) + 16;
        if self.site == 3 {
            if fused {
                return self.plan.gelu(d, values, output, self.linear.bias.ptr);
            }
            let width = 4 * self.plan.width;
            unsafe {
                d.stream
                    .launch_builder(&self.kernels.gelu)
                    .arg(&values)
                    .arg(&values)
                    .arg(&self.plan.rows)
                    .arg(&1u32)
                    .arg(&width)
                    .arg(&u64::from(width))
                    .arg(&0u64)
                    .arg(&1u64)
                    .arg(&u64::from(width))
                    .arg(&0u64)
                    .arg(&1u64)
                    .arg(&1i32)
                    .launch(self.plan.grids[3])?;
            }
        } else {
            let part = [0, 2, 3][self.site];
            let affine = if self.site == 1 {
                [ptr(&self.parameters[1], d), ptr(&self.parameters[2], d)]
            } else {
                [0, 0]
            };
            let inputs = [
                values,
                ptr(&self.delta, d),
                ptr(&self.parameters[0], d) + (part * 2112 * 4) as u64,
                affine[0],
                affine[1],
            ];
            let normalized = ptr(&self.normalized, d) + 16;
            if fused {
                return self.plan.row(
                    d,
                    inputs,
                    [normalized, output, self.linear.bias.ptr],
                    self.site,
                );
            }
            self.kernels.prepare_row_norm(
                d,
                inputs,
                normalized,
                [self.plan.rows as usize, 2112],
                self.site,
            )?;
        }

        unsafe {
            d.stream
                .launch_builder(self.fill)
                .arg(&output)
                .arg(&self.linear.bias.ptr)
                .arg(&(u64::from(self.plan.rows) * u64::from(self.plan.output_widths[self.site])))
                .arg(&self.plan.output_widths[self.site])
                .launch(grid(
                    (self.plan.rows as usize * self.plan.output_widths[self.site] as usize)
                        .div_ceil(256)
                        .min(65535),
                    256,
                ))?;
        }
        Ok(())
    }
    fn gemm(&self, blas: &Blas) -> Result<()> {
        let input = if self.site == 3 {
            &self.hidden
        } else {
            &self.normalized
        };
        self.linear.run_prefilled(
            blas,
            self.plan.rows as usize,
            ptr(input, self.device) + 16,
            ptr(&self.output, self.device) + 16,
        )
    }
    fn snapshot(&self, blas: &Blas, fused: bool) -> Result<Vec<Vec<f16>>> {
        self.produce(fused)?;
        let d = self.device;
        let input_count = self.plan.rows as usize * self.linear.weight.shape[1] as usize;
        let mut result = vec![bias_guarded_output(d, &self.hidden, input_count)?];
        if self.site != 3 {
            result.push(bias_guarded_output(d, &self.normalized, input_count)?);
        }
        result.push(bias_guarded_output(
            d,
            &self.output,
            self.plan.rows as usize * self.plan.output_widths[self.site] as usize,
        )?);
        self.gemm(blas)?;
        result.push(bias_guarded_output(
            d,
            &self.output,
            self.plan.rows as usize * self.plan.output_widths[self.site] as usize,
        )?);
        Ok(result)
    }
    fn capture(
        &self,
        blas: &Blas,
        fused: bool,
        gemm: bool,
    ) -> Result<crate::backend::gpu::CudaGraph> {
        use cudarc::driver::sys;
        self.device.finish_upload()?;
        self.device
            .stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let launch = self
            .produce(fused)
            .and_then(|_| if gemm { self.gemm(blas) } else { Ok(()) });
        let graph = crate::backend::cuda::skinny_fault::end_capture(
            self.device.stream.clone(),
            sys::CUgraphInstantiate_flags(0),
        );
        launch?;
        graph?.context("producer graph missing")
    }
    fn graph_output(&self) -> Result<Vec<Vec<f16>>> {
        let input_count = self.plan.rows as usize * self.linear.weight.shape[1] as usize;
        let mut result = vec![bias_guarded_output(self.device, &self.hidden, input_count)?];
        if self.site != 3 {
            result.push(bias_guarded_output(
                self.device,
                &self.normalized,
                input_count,
            )?);
        }
        result.push(bias_guarded_output(
            self.device,
            &self.output,
            self.plan.rows as usize * self.plan.output_widths[self.site] as usize,
        )?);
        Ok(result)
    }
}

#[cfg(feature = "cuda")]
fn producer_snapshot_bits(expected: &[Vec<f16>], actual: &[Vec<f16>]) -> Result<u64> {
    ensure!(
        expected.len() == actual.len(),
        "producer snapshot planes differ"
    );
    expected
        .iter()
        .zip(actual)
        .try_fold(0, |sum, (a, b)| Ok(sum + context_projection_bits(a, b)?))
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "requires admitted CUDA and published Hi3D F16 checkpoints"]
fn hi3d_producer_bias_published_identity_gpu() -> Result<()> {
    producer_bias_identity(true)
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "requires admitted CUDA and FF_F16_QKV_FIXTURES configs"]
fn hi3d_producer_bias_synthetic_identity_gpu() -> Result<()> {
    producer_bias_identity(false)
}

#[cfg(feature = "cuda")]
fn producer_bias_identity(published: bool) -> Result<()> {
    let d = Device::new(0)?;
    let ops = Ops::new(&d.ctx)?;
    let fill = cubin::module(&d.ctx, "q38_common")?.load_function("q38_bias_fill_f16")?;
    let mut blas = Blas::new(
        &d,
        &ops,
        &env_path("FLYINGFISH_RUNTIME_DIR")?,
        Rc::new(Closure::new(true, "F16 producer bias gate".into())),
    )?;
    blas.prepare_f16_biased()?;
    let fixture: Value = if published {
        Value::Null
    } else {
        serde_json::from_slice(&std::fs::read(
            env_path("FF_F16_QKV_FIXTURES")?.join("qkv.json"),
        )?)?
    };
    let (mut cells, mut defects, mut resource_failures) = (0, 0, 0);
    for (owner, component) in ["transformer_512", "transformer_1024"]
        .into_iter()
        .enumerate()
    {
        let checkpoint = if published {
            Some(Hi3DFlowCheckpoint::open(
                &env_path("FF_HI3D_MODEL")?,
                component,
            )?)
        } else {
            None
        };
        let spec = if let Some(c) = &checkpoint {
            c.spec.flow_spec()
        } else {
            ensure!(
                fixture["models"][owner]["component"] == component,
                "producer fixture component differs"
            );
            serde_json::from_value::<crate::pixal3d::Hi3DFlowSpec>(
                fixture["models"][owner]["config"].clone(),
            )?
            .flow_spec()
        };
        ensure!(
            spec.model_channels == 2112
                && spec.num_heads == 22
                && spec.num_blocks == 24
                && spec.feed_forward_width() == 8448,
            "producer published geometry differs"
        );
        let kernels = Kernels::load::<f16>(&d, &spec)?;
        let tensors = checkpoint
            .as_ref()
            .map(|c| c.mapped.component_tensors())
            .transpose()?;
        for block in 0..24 {
            for (site, (name, input, output)) in [
                ("self_attn.to_qkv", 2112, 6336),
                ("cross_attn.to_q", 2112, 2112),
                ("mlp.mlp.0", 2112, 8448),
                ("mlp.mlp.2", 8448, 2112),
            ]
            .into_iter()
            .enumerate()
            {
                let tag = 1 + owner * 24 * 4 + block * 4 + site;
                let load = |name: &str, shape: &[usize]| -> Result<Vec<f16>> {
                    let count: usize = shape.iter().product();
                    if let Some(tensors) = &tensors {
                        let key = format!("blocks.{block}.{name}");
                        let tensor = tensors
                            .get(&key)
                            .with_context(|| format!("missing producer tensor {key}"))?;
                        ensure!(
                            tensor.dtype == "F16"
                                && tensor.shape == shape
                                && tensor.data.len() == 2 * count,
                            "producer F16 tensor layout {key}"
                        );
                        let values: Vec<_> = tensor
                            .data
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|b| f16::from_le_bytes(*b))
                            .collect();
                        ensure!(
                            values.iter().all(|v| v.is_finite()),
                            "nonfinite producer weight"
                        );
                        Ok(values)
                    } else {
                        Ok((0..count)
                            .map(|i| bias_pattern(i, tag + name.len() * 701))
                            .collect())
                    }
                };
                let load_parameter = |name: &str, count: usize| -> Result<CudaSlice<f32>> {
                    let values = if let Some(tensors) = &tensors {
                        let key = format!("blocks.{block}.{name}");
                        let tensor = tensors
                            .get(&key)
                            .with_context(|| format!("missing producer parameter {key}"))?;
                        ensure!(
                            tensor.dtype == "F32"
                                && tensor.shape
                                    == if name == "modulation" {
                                        vec![1, count]
                                    } else {
                                        vec![count]
                                    }
                                && tensor.data.len() == 4 * count,
                            "producer parameter layout {key}"
                        );
                        tensor
                            .data
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|b| f32::from_le_bytes(*b))
                            .collect::<Vec<_>>()
                    } else {
                        (0..count)
                            .map(|i| f32::from(bias_pattern(i, tag + name.len() * 13)) / 8.0)
                            .collect()
                    };
                    ensure!(
                        values.iter().all(|v| v.is_finite()),
                        "nonfinite producer parameter"
                    );
                    Ok(d.stream.clone_htod(&values)?)
                };
                let weight = d
                    .stream
                    .clone_htod(&load(&format!("{name}.weight"), &[output, input])?)?;
                let bias = d
                    .stream
                    .clone_htod(&load(&format!("{name}.bias"), &[output])?)?;
                let linear = Linear {
                    weight: dense(&weight, &d, [output as u32, input as u32])?,
                    bias: dense(&bias, &d, [output as u32])?,
                };
                for rows in [1usize, 257, 2548, 13019, 22775] {
                    let guard = f16::from_f32(-123.0);
                    let mut initial = vec![guard; rows * input + 16];
                    for (i, value) in initial[8..8 + rows * input].iter_mut().enumerate() {
                        *value = bias_pattern(i, tag + 313);
                    }
                    let mut case = ProducerCase {
                        device: &d,
                        kernels: &kernels,
                        plan: ProducerBias::new(&d, rows, 2112)?,
                        fill: &fill,
                        site,
                        linear,
                        hidden: d.stream.clone_htod(&initial)?,
                        initial,
                        delta: d.stream.clone_htod(
                            &(0..rows * 2112)
                                .map(|i| bias_pattern(i, tag + 977))
                                .collect::<Vec<_>>(),
                        )?,
                        normalized: d.stream.clone_htod(&vec![guard; rows * input + 16])?,
                        output: d.stream.clone_htod(&vec![guard; rows * output + 16])?,
                        parameters: [
                            load_parameter("modulation", 12672)?,
                            load_parameter("norm2.weight", 2112)?,
                            load_parameter("norm2.bias", 2112)?,
                        ],
                    };
                    let expected = case.snapshot(&blas, false)?;
                    case.reset()?;
                    let repeat = case.snapshot(&blas, false)?;
                    ensure!(
                        producer_snapshot_bits(&expected, &repeat)? == 0,
                        "producer old repeat differs"
                    );
                    drop(repeat);
                    case.reset()?;
                    let actual = case.snapshot(&blas, true)?;
                    let eager_bits = producer_snapshot_bits(&expected, &actual)?;
                    drop(actual);
                    case.reset()?;
                    let old_preparation = case.capture(&blas, false, false)?;
                    old_preparation.launch()?;
                    ensure!(
                        producer_snapshot_bits(
                            &expected[..expected.len() - 1],
                            &case.graph_output()?
                        )? == 0,
                        "producer old initialization graph differs"
                    );
                    case.reset()?;
                    let new_preparation = case.capture(&blas, true, false)?;
                    new_preparation.launch()?;
                    let graph_prepare_bits = producer_snapshot_bits(
                        &expected[..expected.len() - 1],
                        &case.graph_output()?,
                    )?;
                    let mut graph_expected = expected;
                    let bias_plane = graph_expected.len() - 2;
                    graph_expected.remove(bias_plane);
                    case.reset()?;
                    let old_graph = case.capture(&blas, false, true)?;
                    let old_resources = producer_graph_resources(&old_graph)?;
                    old_graph.launch()?;
                    ensure!(
                        producer_snapshot_bits(&graph_expected, &case.graph_output()?)? == 0,
                        "producer old graph differs"
                    );
                    case.reset()?;
                    let new_graph = case.capture(&blas, true, true)?;
                    let new_resources = producer_graph_resources(&new_graph)?;
                    new_graph.launch()?;
                    let graph_bits =
                        producer_snapshot_bits(&graph_expected, &case.graph_output()?)?;
                    let select = |resources: &[Value], phase: &str| {
                        resources
                            .iter()
                            .filter(|r| r["phase"] == phase)
                            .cloned()
                            .collect::<Vec<_>>()
                    };
                    let old_producers = select(&old_resources, "producer");
                    let new_producers = select(&new_resources, "producer");
                    ensure!(
                        old_producers.len() == 1
                            && new_producers.len() == 1
                            && select(&old_resources, "bias_fill").len() == 1
                            && select(&new_resources, "bias_fill").is_empty(),
                        "producer fusion graph launch counts differ"
                    );
                    let vendor_equal = select(&old_resources, "vendor")
                        == select(&new_resources, "vendor")
                        && old_resources
                            .iter()
                            .filter(|r| r["kind"] != "kernel")
                            .eq(new_resources.iter().filter(|r| r["kind"] != "kernel"));
                    let resources_valid = new_producers[0]["local_bytes"] == 0
                        && new_producers[0]["active_warps"].as_i64()
                            >= old_producers[0]["active_warps"].as_i64();
                    let defect = eager_bits != 0
                        || graph_bits != 0
                        || graph_prepare_bits != 0
                        || !vendor_equal;
                    defects += usize::from(defect);
                    resource_failures += usize::from(!resources_valid);
                    cells += 1;
                    println!(
                        "{} F16_PRODUCER_BIAS_IDENTITY published={published} owner={owner} block={block} role={site} rows={rows} input={input} output={output} eager_bits={eager_bits} graph_bits={graph_bits} graph_prepare_bits={graph_prepare_bits} vendor_equal={vendor_equal} old_repeat_bits=0 old_graph_bits=0 resources_valid={resources_valid} old_resources={} candidate_resources={} threshold_bits=0",
                        if defect { "DEFECT" } else { "PASS" },
                        serde_json::json!(old_resources),
                        serde_json::json!(new_resources)
                    );
                }
            }
        }
    }
    let control = producer_bias_index_control(&d)?;
    defects += usize::from(!control);
    println!(
        "F16_PRODUCER_BIAS_RESULT published={published} cells={cells} controls=1 defects={defects} resource_failures={resource_failures} threshold_bits=0 timing=false"
    );
    ensure!(cells == 960, "producer cell count differs");
    ensure!(
        resource_failures == 0,
        "producer resource failures={resource_failures}"
    );
    ensure!(defects == 0, "producer finite defects={defects}");
    Ok(())
}

#[cfg(feature = "cuda")]
fn producer_bias_index_control(d: &Device) -> Result<bool> {
    let rows = 257usize;
    let h = 2112usize;
    let plan = ProducerBias::new(d, rows, h)?;
    let correct: Vec<_> = (0..3 * h).map(|i| bias_pattern(i, 991)).collect();
    let wrong: Vec<_> = (0..3 * h)
        .map(|i| {
            correct[if i < h {
                i
            } else if i < 2 * h {
                i + h
            } else {
                i - h
            }]
        })
        .collect();
    let expected: Vec<_> = (0..rows * 3 * h).map(|i| correct[i % (3 * h)]).collect();
    let mutant: Vec<_> = (0..rows * 3 * h).map(|i| wrong[i % (3 * h)]).collect();
    let margin = context_projection_bits(&expected, &mutant)?;
    ensure!(
        margin > 0,
        "producer control reference does not discriminate planes"
    );
    let hidden = d.stream.alloc_zeros::<f16>(rows * h)?;
    let normalized = d.stream.alloc_zeros::<f16>(rows * h)?;
    let output = d
        .stream
        .clone_htod(&vec![f16::from_f32(-123.0); rows * 3 * h + 16])?;
    let modulation = d.stream.alloc_zeros::<f32>(6 * h)?;
    let inputs = [ptr(&hidden, d), 0, ptr(&modulation, d), 0, 0];
    let destination = [ptr(&normalized, d), ptr(&output, d) + 16, 0];
    let mut observed = Vec::new();
    for bias in [&correct, &wrong] {
        let bias = d.stream.clone_htod(bias)?;
        plan.row(
            d,
            inputs,
            [destination[0], destination[1], ptr(&bias, d)],
            0,
        )?;
        observed.push(bias_guarded_output(d, &output, rows * 3 * h)?);
    }
    let positive = context_projection_bits(&expected, &observed[0])?;
    let changed = context_projection_bits(&expected, &observed[1])?;
    let prefix: u64 = (0..rows)
        .map(|r| {
            context_projection_bits(
                &expected[r * 3 * h..r * 3 * h + h],
                &observed[1][r * 3 * h..r * 3 * h + h],
            )
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .sum();
    let valid = positive == 0 && changed == margin && prefix == 0;
    println!(
        "{} F16_PRODUCER_BIAS_INDEX_CONTROL positive_bits={positive} mutant_bits={changed} reference_margin_bits={margin} unchanged_plane0_bits={prefix} threshold_bits=0",
        if valid { "PASS" } else { "DEFECT" }
    );
    Ok(valid)
}
