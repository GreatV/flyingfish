#[cfg(feature = "cuda")]
use super::*;

#[test]
#[cfg(feature = "cuda")]
#[ignore = "requires admitted CUDA"]
fn hi3d_qkv_preparation_identity_gpu() -> Result<()> {
    use cudarc::driver::sys::{self, CUfunction_attribute as F};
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
    let spec = hi3d_flow_spec(64);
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
    let gamma = [17usize, 53]
        .iter()
        .map(|seed| -> Result<CudaSlice<f32>> {
            let values: Vec<_> = (0..2112)
                .map(|i| 0.5 + ((i * *seed % 101) as f32) / 100.0)
                .collect();
            device
                .stream
                .clone_htod(&values)
                .context("upload F32 norm weights")
        })
        .collect::<Result<Vec<_>>>()?;
    for rows in [33usize, 22775] {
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
                .map(|_| {
                    device
                        .stream
                        .clone_htod(&vec![sentinel; count + 8])
                        .context("allocate guarded QKV slice")
                })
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
            sys::cuGraphGetNodes(graph.cu_graph(), std::ptr::null_mut(), &mut nodes).result()?;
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
        if rows == 33 {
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
            controls += 1;
        }
        cells += 1;
    }
    ensure!(
        cells == 2 && controls == 1 && defects == 0,
        "QKV preparation candidate defects"
    );
    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "requires admitted CUDA"]
fn hi3d_norm_silu_synthetic_identity_gpu() -> Result<()> {
    let d = Device::new(0)?;
    let (mut cells, mut defects, mut controls) = (0, 0, 0);
    let spec = hi3d_flow_spec(64);
    let load = |name: &str, width: usize| -> Vec<f32> {
        (0..width)
            .map(|i| {
                let v = ((i * 37 + name.len() * 131) % 65521) as f32 / 65521.0 - 0.5;
                if name.ends_with("weight") {
                    1.0 + v
                } else {
                    v / 8.0
                }
            })
            .collect()
    };
    let mut k = Kernels::load::<f16>(&d, &spec)?;
    for (name, input, hidden, rows) in [
        ("input_blocks.0", 256, 128, 33usize),
        ("input_blocks.1", 256, 1056, 2548),
        ("out_blocks.0", 4224, 128, 22775),
        ("out_blocks.1", 512, 128, 257),
    ] {
        let weight = d
            .stream
            .clone_htod(&load(&format!("{name}.norm1.weight"), input))?;
        let bias = d
            .stream
            .clone_htod(&load(&format!("{name}.norm1.bias"), input))?;
        let parameters: Vec<_> = load(&format!("{name}.emb_layers.1.bias"), 2 * hidden)
            .into_iter()
            .map(f16::from_f32)
            .collect();
        let parameters = d.stream.clone_htod(&parameters)?;
        for modulated in [false, true] {
            let width = if modulated { hidden } else { input };
            let affine = if modulated {
                [0, 0]
            } else {
                [ptr(&weight, &d), ptr(&bias, &d)]
            };
            let modulation = if modulated { ptr(&parameters, &d) } else { 0 };
            defects += norm_silu_case(&d, &mut k, [rows, width], affine, modulation)?;
            cells += 1;
        }
    }
    defects += usize::from(!norm_silu_round_control(&d, &mut k)?);
    controls += 1;
    ensure!(
        cells == 8 && controls == 1 && defects == 0,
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
    let d = Device::new(0)?;
    let mut cells = 0;
    let mut defects = 0;
    for (rows, parents) in [(33, 11), (99928, 22775)] {
        defects += io_concat_case(&d, [rows, parents], [2112, 2112], rows == 33)?;
        defects += io_norm_upcast_case(&d, rows, rows == 33)?;
        cells += 2;
    }
    defects += io_concat_case(&d, [33, 11], [31, 33], false)?;
    cells += 1;
    ensure!(
        cells == 5 && defects == 0,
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
#[ignore = "requires admitted CUDA"]
fn hi3d_row_norm_identity_gpu() -> Result<()> {
    use cudarc::driver::sys::{self, CUfunction_attribute as F};
    let device = Device::new(0)?;
    let mut defects = 0;
    let mut cells = 0;
    let mut controls = 0;
    let kernels = Kernels::load::<f16>(&device, &hi3d_flow_spec(64))?;
    let functions = kernels.row_norm.as_ref().context("row kernels missing")?;
    let old_warps = kernels
        .norm
        .occupancy_max_active_blocks_per_multiprocessor(256, 0, None)?
        * 8;
    for kernel in functions {
        let local = kernel.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
        let blocks = kernel.occupancy_max_active_blocks_per_multiprocessor(256, 0, None)?;
        ensure!(
            local == 0 && blocks * 8 >= old_warps,
            "row fusion resource defect"
        );
    }
    let param = |len: usize, seed: usize, offset: f32| -> Result<CudaSlice<f32>> {
        let values: Vec<_> = (0..len)
            .map(|i| offset + (((i * seed % 97) as f32) - 48.0) / 128.0)
            .collect();
        device
            .stream
            .clone_htod(&values)
            .context("upload IO norm param")
    };
    let modulation = param(12672, 29, 0.0)?;
    let weight = param(2112, 31, 1.0)?;
    let bias = param(2112, 43, 0.0)?;
    for rows in [33usize, 22775] {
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
            device
                .stream
                .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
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
            let graph_bits = bits(&reference[0], &captured[0]) + bits(&reference[1], &captured[1]);
            let valid = hidden_bits == 0 && norm_bits == 0 && graph_bits == 0;
            defects += usize::from(!valid);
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
                controls += 1;
            }
            cells += 1;
        }
    }
    ensure!(
        cells == 6 && controls == 1 && defects == 0,
        "row fusion candidate defects"
    );
    Ok(())
}

pub(super) fn flow_padded_identity(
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

pub(in crate::backend::gpu::models::pixal3d) fn flow_norm_silu_identity(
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

pub(in crate::backend::gpu::models::pixal3d) fn flow_io_preparation_identity(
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

pub(in crate::backend::gpu::models::pixal3d) fn flow_gather_identity(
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

pub(in crate::backend::gpu::models::pixal3d) fn flow_attention_identity(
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

pub(in crate::backend::gpu::models::pixal3d) fn flow_bias_identity(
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

pub(in crate::backend::gpu::models::pixal3d) fn flow_context_identity(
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
pub(super) fn producer_graph_resources(graph: &cudarc::driver::CudaGraph) -> Result<Vec<Value>> {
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
        let graph = crate::backend::gpu::ops::linear::skinny_fault::end_capture(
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
pub(super) fn producer_snapshot_bits(expected: &[Vec<f16>], actual: &[Vec<f16>]) -> Result<u64> {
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
#[ignore = "requires admitted CUDA"]
fn hi3d_producer_bias_synthetic_identity_gpu() -> Result<()> {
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
    let (mut cells, mut defects, mut resource_failures) = (0, 0, 0);
    let kernels = Kernels::load::<f16>(&d, &hi3d_flow_spec(64))?;
    for (site, (name, input, output)) in [
        ("self_attn.to_qkv", 2112, 6336),
        ("cross_attn.to_q", 2112, 2112),
        ("mlp.mlp.0", 2112, 8448),
        ("mlp.mlp.2", 8448, 2112),
    ]
    .into_iter()
    .enumerate()
    {
        let tag = 1 + site;
        let load = |suffix: &str, count: usize| -> Vec<f16> {
            (0..count)
                .map(|i| bias_pattern(i, tag + suffix.len() * 701))
                .collect()
        };
        let load_parameter = |suffix: &str, count: usize| -> Result<CudaSlice<f32>> {
            let values: Vec<_> = (0..count)
                .map(|i| f32::from(bias_pattern(i, tag + suffix.len() * 13)) / 8.0)
                .collect();
            d.stream.clone_htod(&values).context("upload producer bias")
        };
        let weight = d
            .stream
            .clone_htod(&load(&format!("{name}.weight"), output * input))?;
        let bias = d
            .stream
            .clone_htod(&load(&format!("{name}.bias"), output))?;
        let linear = Linear {
            weight: dense(&weight, &d, [output as u32, input as u32])?,
            bias: dense(&bias, &d, [output as u32])?,
        };
        for rows in [257usize, 22775] {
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
                producer_snapshot_bits(&expected[..expected.len() - 1], &case.graph_output()?)?
                    == 0,
                "producer old initialization graph differs"
            );
            case.reset()?;
            let new_preparation = case.capture(&blas, true, false)?;
            new_preparation.launch()?;
            let graph_prepare_bits =
                producer_snapshot_bits(&expected[..expected.len() - 1], &case.graph_output()?)?;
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
            let graph_bits = producer_snapshot_bits(&graph_expected, &case.graph_output()?)?;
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
            let vendor_equal = select(&old_resources, "vendor") == select(&new_resources, "vendor")
                && old_resources
                    .iter()
                    .filter(|r| r["kind"] != "kernel")
                    .eq(new_resources.iter().filter(|r| r["kind"] != "kernel"));
            let resources_valid = new_producers[0]["local_bytes"] == 0
                && new_producers[0]["active_warps"].as_i64()
                    >= old_producers[0]["active_warps"].as_i64();
            let defect =
                eager_bits != 0 || graph_bits != 0 || graph_prepare_bits != 0 || !vendor_equal;
            defects += usize::from(defect);
            resource_failures += usize::from(!resources_valid);
            cells += 1;
        }
    }
    let control = producer_bias_index_control(&d)?;
    defects += usize::from(!control);
    ensure!(cells == 8, "producer cell count differs");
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

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a GPU window"]
fn pixal3d_fp16_store_fault_controls_gpu() -> Result<()> {
    use crate::backend::gpu::ops::common::{begin_fp16_batch, flat, run_fp16_fault};

    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let fp16_store = device.info.arch.fp16_stored_half();
    let spec = hi3d_flow_spec(64);
    let k = Kernels::load::<f16>(&device, &spec)?;
    let dk = super::super::decoder::DecoderKernels::load(&device, true)?;
    let check = |label: &str, module: &str, res: Result<()>| -> Result<()> {
        if fp16_store {
            let err = res.expect_err("pixal3d FP16 store fault escaped");
            ensure!(
                format!("{err:#}").contains(module),
                "{label} error missing {module}: {err:#}"
            );
        } else {
            res?;
        }
        Ok(())
    };

    let width = spec.model_channels;
    let mut f32_in = s.alloc_zeros::<f32>(width)?;
    let f16_in = s.alloc_zeros::<f16>(width)?;
    let f16_y = s.alloc_zeros::<f16>(width)?;
    let f16_zeros = s.alloc_zeros::<f16>(width)?;
    let f32_zeros = s.alloc_zeros::<f32>(width)?;
    let mut f32_bias = s.alloc_zeros::<f32>(width)?;

    let mut run_k_cast = |v: f32| -> Result<()> {
        s.memcpy_htod(&vec![v; width], &mut f32_in)?;
        k.cast(&device, ptr(&f32_in, &device), ptr(&f16_y, &device), width)
    };
    let mut run_k_norm = |b: f32| -> Result<()> {
        s.memcpy_htod(&vec![b; width], &mut f32_bias)?;
        k.norm(
            &device,
            ptr(&f16_in, &device),
            ptr(&f16_y, &device),
            [1, width],
            [ptr(&f32_zeros, &device), ptr(&f32_bias, &device)],
            (1e-6, false),
        )
    };
    let mut f16_ones = s.clone_htod(&vec![f16::ONE; width])?;
    let mut f16_rhs = s.alloc_zeros::<f16>(width)?;
    let mut run_k_res = |a_val: f16, b_val: f16| -> Result<()> {
        s.memcpy_htod(&vec![a_val; width], &mut f16_ones)?;
        s.memcpy_htod(&vec![b_val; width], &mut f16_rhs)?;
        k.residual(
            &device,
            ptr(&f16_ones, &device),
            ptr(&f16_rhs, &device),
            width,
        )
    };
    let mut modulation = s.alloc_zeros::<f32>(6 * width)?;
    let mut run_k_mod = |shift: f32| -> Result<()> {
        let mut mhost = vec![0.0f32; 6 * width];
        mhost[0] = shift;
        s.memcpy_htod(&mhost, &mut modulation)?;
        let shift_ptr = ptr(&modulation, &device);
        let scale_ptr = shift_ptr + (width * size_of::<f32>()) as u64;
        run_fp16_fault(&k.modulate_fault, s, || unsafe {
            s.launch_builder(&k.modulate)
                .arg(&ptr(&f16_zeros, &device))
                .arg(&shift_ptr)
                .arg(&scale_ptr)
                .arg(&0u64)
                .arg(&ptr(&f16_y, &device))
                .arg(&1i32)
                .arg(&(width as i32))
                .arg(&((6 * width) as u64))
                .arg(&1u32)
                .launch(crate::backend::gpu::LaunchConfig {
                    grid_dim: (1, width.div_ceil(256) as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            Ok(())
        })
    };
    let head_dim = width / spec.num_heads;
    let mut rotary = s.alloc_zeros::<f32>(head_dim)?;
    let mut rope_x = s.clone_htod(&vec![f16::ONE; width])?;
    let mut run_k_rope = |cos_val: f32| -> Result<()> {
        s.memcpy_htod(&vec![f16::ONE; width], &mut rope_x)?;
        let mut rhost = vec![0.0f32; head_dim];
        rhost[0] = cos_val;
        s.memcpy_htod(&rhost, &mut rotary)?;
        run_fp16_fault(&k.rope_fault, s, || unsafe {
            s.launch_builder(&k.rope)
                .arg(&ptr(&rope_x, &device))
                .arg(&ptr(&rotary, &device))
                .arg(&1i32)
                .arg(&(spec.num_heads as i32))
                .arg(&(head_dim as i32))
                .arg(&(head_dim as i32))
                .arg(&1i32)
                .launch(flat(width / 2))?;
            Ok(())
        })
    };

    run_k_cast(65504.0)?;
    run_k_norm(65504.0)?;
    run_k_res(f16::from_f32(65504.0), f16::ZERO)?;
    run_k_mod(65504.0)?;
    run_k_rope(65504.0)?;
    for (label, v, a, b) in [
        ("pos_overflow", 65520.0f32, 65504.0f32, 32.0f32),
        ("neg_overflow", -70000.0, -65504.0, -8192.0),
        ("nan", f32::NAN, 1.0, f32::NAN),
        ("pos_inf", f32::INFINITY, 1.0, f32::INFINITY),
    ] {
        check(label, "Pixal3D vision_ops", run_k_cast(v))?;
        check(label, "Pixal3D q38_common", run_k_norm(v))?;
        check(
            label,
            "Pixal3D norm",
            run_k_res(f16::from_f32(a), f16::from_f32(b)),
        )?;
        check(label, "Pixal3D modulate", run_k_mod(v))?;
        check(label, "Pixal3D rope", run_k_rope(v))?;
    }
    run_k_cast(65504.0)?;
    run_k_norm(65504.0)?;
    run_k_res(f16::from_f32(65504.0), f16::ZERO)?;
    run_k_mod(65504.0)?;
    run_k_rope(65504.0)?;

    let mut run_dk_cast = |v: f32| -> Result<()> {
        s.memcpy_htod(&vec![v; width], &mut f32_in)?;
        dk.cast(
            &device,
            [ptr(&f32_in, &device), ptr(&f16_y, &device)],
            width,
            false,
        )
    };
    let mut run_dk_norm = |b: f32| -> Result<()> {
        s.memcpy_htod(&vec![b; width], &mut f32_bias)?;
        dk.norm(
            &device,
            [ptr(&f16_in, &device), ptr(&f16_y, &device)],
            [1, width],
            [ptr(&f32_zeros, &device), ptr(&f32_bias, &device)],
            [false, false],
            1e-6,
        )
    };
    let (side, ci, co) = (4usize, 32usize, 64usize);
    let mut conv_x = s.alloc_zeros::<f16>(side.pow(3) * ci)?;
    let mut conv_w = s.alloc_zeros::<f16>(co * ci * 27)?;
    let conv_y = s.alloc_zeros::<f16>(side.pow(3) * co)?;
    let conv_cfg = super::super::decoder::structure_implicit_launch(side, co, true)?;
    let mut run_conv = |xv: f16, wv: f16| -> Result<()> {
        let mut xhost = vec![f16::ZERO; side.pow(3) * ci];
        xhost[0] = xv;
        let mut whost = vec![f16::ZERO; co * ci * 27];
        whost[13] = wv;
        s.memcpy_htod(&xhost, &mut conv_x)?;
        s.memcpy_htod(&whost, &mut conv_w)?;
        run_fp16_fault(&dk.conv3d_fault, s, || unsafe {
            s.launch_builder(&dk.implicit16)
                .arg(&ptr(&conv_x, &device))
                .arg(&ptr(&conv_w, &device))
                .arg(&ptr(&conv_y, &device))
                .arg(&(side as u32))
                .arg(&(ci as u32))
                .arg(&(co as u32))
                .launch(conv_cfg)?;
            Ok(())
        })
    };
    run_dk_cast(65504.0)?;
    run_dk_norm(65504.0)?;
    run_conv(f16::from_f32(65504.0), f16::ONE)?;
    for (label, v, cx, cw) in [
        (
            "pos_overflow",
            65520.0f32,
            f16::from_f32(43680.0),
            f16::from_f32(1.5),
        ),
        (
            "neg_overflow",
            -70000.0,
            f16::from_f32(40000.0),
            f16::from_f32(-1.75),
        ),
        ("nan", f32::NAN, f16::NAN, f16::ONE),
        ("pos_inf", f32::INFINITY, f16::INFINITY, f16::ONE),
    ] {
        check(label, "Pixal3D decoder vision_ops", run_dk_cast(v))?;
        check(label, "Pixal3D decoder q38_common", run_dk_norm(v))?;
        check(label, "Pixal3D decoder conv3d_implicit", run_conv(cx, cw))?;
    }
    let batch = begin_fp16_batch(fp16_store, s)?;
    run_conv(f16::from_f32(43680.0), f16::from_f32(1.5))?;
    check(
        "batched_conv3d",
        "Pixal3D decoder conv3d_implicit",
        batch.finish(),
    )?;
    run_dk_cast(65504.0)?;
    run_dk_norm(65504.0)?;
    run_conv(f16::from_f32(65504.0), f16::ONE)?;
    Ok(())
}

#[cfg(feature = "cuda")]
fn expect_pixal3d_fp16_fault(
    fp16_store: bool,
    label: &str,
    module: &str,
    res: Result<()>,
) -> Result<()> {
    if fp16_store {
        let err = res.expect_err("pixal3d closeout FP16 store fault escaped");
        ensure!(
            format!("{err:#}").contains(module),
            "{label} error missing {module}: {err:#}"
        );
    } else {
        res?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a GPU window"]
fn pixal3d_checked_downcast_fp16_fault_controls_gpu() -> Result<()> {
    use crate::backend::gpu::ops::common::{flat, run_fp16_fault};

    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let fp16_store = device.info.arch.fp16_stored_half();
    let ops = PixalOps::load(&device)?;
    let n = 64usize;
    let mut f32_in = s.alloc_zeros::<f32>(n)?;
    let mut f16_out = s.alloc_zeros::<f16>(n)?;
    let mut run_checked = |v: f32| -> Result<()> {
        s.memcpy_htod(&vec![v; n], &mut f32_in)?;
        run_fp16_fault(&ops.vision_fault, s, || unsafe {
            s.launch_builder(&ops.downcast_f16)
                .arg(&f32_in)
                .arg(&mut f16_out)
                .arg(&(n as u32))
                .launch(flat(n))?;
            Ok(())
        })
    };
    run_checked(65504.0)?;
    if fp16_store {
        for (label, v) in [
            ("mid_overflow", 65519.0f32),
            ("pos_overflow", 65520.0),
            ("neg_overflow", -70000.0),
            ("nan", f32::NAN),
        ] {
            expect_pixal3d_fp16_fault(fp16_store, label, "Pixal3D vision ops", run_checked(v))?;
        }
        run_checked(65504.0)?;
    }
    s.synchronize()?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a GPU window"]
fn pixal3d_sparse_norm_fp16_fault_controls_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let fp16_store = device.info.arch.fp16_stored_half();
    let spec = hi3d_flow_spec(64);
    let k_f16 = Kernels::load::<f16>(&device, &spec)?;
    let sites = SparseSites::new(vec![[0, 0, 0, 0], [0, 0, 0, 1]])?;
    let parent = SparseSites::new(vec![[0, 0, 0, 0]])?;
    let (c, h) = (4usize, 4usize);
    let mut half_w: FlowWeights<f16> = BTreeMap::new();
    let mut float_w: FlowWeights<f32> = BTreeMap::new();
    float_w.insert("t_embedder.mlp.2.bias".into(), s.alloc_zeros(h)?);
    float_w.insert("input_layer.bias".into(), s.alloc_zeros(c)?);
    for (name, input, output) in [
        ("input_blocks.0", c, c),
        ("input_blocks.1", c, h),
        ("out_blocks.0", 2 * h, c),
        ("out_blocks.1", 2 * c, c),
    ] {
        let hidden = output / 2;
        float_w.insert(format!("{name}.norm1.weight"), s.alloc_zeros(input)?);
        float_w.insert(format!("{name}.norm1.bias"), s.alloc_zeros(input)?);
        half_w.insert(
            format!("{name}.conv1.conv.weight"),
            s.alloc_zeros(hidden * 27 * input)?,
        );
        half_w.insert(format!("{name}.conv1.conv.bias"), s.alloc_zeros(hidden)?);
        half_w.insert(
            format!("{name}.conv2.conv.weight"),
            s.alloc_zeros(hidden * 27 * hidden)?,
        );
        half_w.insert(format!("{name}.conv2.conv.bias"), s.alloc_zeros(hidden)?);
        half_w.insert(
            format!("{name}.emb_layers.1.weight"),
            s.alloc_zeros(2 * hidden * h)?,
        );
        half_w.insert(
            format!("{name}.emb_layers.1.bias"),
            s.alloc_zeros(2 * hidden)?,
        );
        half_w.insert(
            format!("{name}.linear.weight"),
            s.alloc_zeros(output * hidden)?,
        );
        half_w.insert(format!("{name}.linear.bias"), s.alloc_zeros(output)?);
        if input != output {
            half_w.insert(
                format!("{name}.skip_connection.weight"),
                s.alloc_zeros(output * input)?,
            );
            half_w.insert(
                format!("{name}.skip_connection.bias"),
                s.alloc_zeros(output)?,
            );
        }
    }
    let mut io = SparseFlowIo::new(
        &device,
        &sites,
        &parent,
        &[0, 0],
        (&half_w, &float_w),
        1 << 20,
    )?;
    s.memcpy_htod(&vec![f16::ONE; 2 * c], &mut io.blocks[3].result)?;
    io.normalize(&device, &k_f16)?;
    s.memcpy_htod(&vec![f16::NAN; 2 * c], &mut io.blocks[3].result)?;
    expect_pixal3d_fp16_fault(
        fp16_store,
        "sparse_norm_nan",
        "pixal3d sparse flow norm",
        io.normalize(&device, &k_f16),
    )?;
    s.memcpy_htod(&vec![f16::ONE; 2 * c], &mut io.blocks[3].result)?;
    io.normalize(&device, &k_f16)?;
    s.synchronize()?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a GPU window"]
fn pixal3d_bf16_kernels_fp16_fault_controls_gpu() -> Result<()> {
    use crate::backend::gpu::ops::common::{fp16_fault_enabled, run_fp16_fault};
    use crate::backend::gpu::testing::physical_half;

    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let fp16_store = device.info.arch.fp16_stored_half();
    let spec = hi3d_flow_spec(64);
    let k = Kernels::load::<bf16>(&device, &spec)?;
    ensure!(fp16_fault_enabled(&k.q38_fault) == fp16_store);
    ensure!(fp16_fault_enabled(&k.norm_fault) == fp16_store);
    ensure!(fp16_fault_enabled(&k.rope_fault) == fp16_store);
    ensure!(fp16_fault_enabled(&k.modulate_fault) == fp16_store);
    ensure!(fp16_fault_enabled(&k.vision_fault) == fp16_store);

    let width = spec.model_channels;
    let head_dim = width / spec.num_heads;
    let mut cast_in = s.alloc_zeros::<f32>(width)?;
    let half_y = s.alloc_zeros::<bf16>(width)?;
    let mut run_cast = |v: f32| -> Result<()> {
        s.memcpy_htod(&vec![v; width], &mut cast_in)?;
        k.cast(
            &device,
            ptr(&cast_in, &device),
            ptr(&half_y, &device),
            width,
        )
    };
    let mut l2_x = s.alloc_zeros::<bf16>(width)?;
    let mut l2_gamma = s.alloc_zeros::<f32>(width)?;
    let mut run_l2 = |xv: f32, g: f32| -> Result<()> {
        let mut xh = vec![physical_half(0.0, fp16_store); width];
        xh[0] = physical_half(xv, fp16_store);
        s.memcpy_htod(&xh, &mut l2_x)?;
        s.memcpy_htod(&vec![g; width], &mut l2_gamma)?;
        k.l2(
            &device,
            ptr(&l2_x, &device),
            ptr(&half_y, &device),
            ptr(&l2_gamma, &device),
            1,
            false,
        )
    };
    let mut res_a = s.alloc_zeros::<bf16>(width)?;
    let mut res_b = s.alloc_zeros::<bf16>(width)?;
    let mut run_res = |a: f32, b: f32| -> Result<()> {
        s.memcpy_htod(&vec![physical_half(a, fp16_store); width], &mut res_a)?;
        s.memcpy_htod(&vec![physical_half(b, fp16_store); width], &mut res_b)?;
        k.residual(&device, ptr(&res_a, &device), ptr(&res_b, &device), width)
    };
    let mut mod_in = s.alloc_zeros::<bf16>(6 * width)?;
    let mut mod_bias = s.alloc_zeros::<f32>(6 * width)?;
    let mod_out = s.alloc_zeros::<bf16>(6 * width)?;
    let mut run_add_mod = |a: f32, b: f32| -> Result<()> {
        s.memcpy_htod(&vec![physical_half(a, fp16_store); 6 * width], &mut mod_in)?;
        s.memcpy_htod(&vec![b; 6 * width], &mut mod_bias)?;
        k.add_modulation(
            &device,
            ptr(&mod_in, &device),
            ptr(&mod_bias, &device),
            ptr(&mod_out, &device),
            6 * width,
        )
    };
    let mut mod_x = s.alloc_zeros::<bf16>(width)?;
    let mut mod_table = s.alloc_zeros::<bf16>(6 * width)?;
    let row_index = s.alloc_zeros::<u32>(1)?;
    let mut run_mod = |xv: f32, shift: f32, scale: f32| -> Result<()> {
        s.memcpy_htod(&vec![physical_half(xv, fp16_store); width], &mut mod_x)?;
        let mut mh = vec![physical_half(0.0, fp16_store); 6 * width];
        mh[0] = physical_half(shift, fp16_store);
        mh[width] = physical_half(scale, fp16_store);
        s.memcpy_htod(&mh, &mut mod_table)?;
        let shift_ptr = ptr(&mod_table, &device);
        let scale_ptr = shift_ptr + (width * size_of::<bf16>()) as u64;
        run_fp16_fault(&k.modulate_fault, s, || unsafe {
            s.launch_builder(&k.modulate)
                .arg(&ptr(&mod_x, &device))
                .arg(&shift_ptr)
                .arg(&scale_ptr)
                .arg(&row_index)
                .arg(&ptr(&half_y, &device))
                .arg(&1i32)
                .arg(&(width as i32))
                .arg(&((6 * width) as u64))
                .arg(&1u32)
                .launch(crate::backend::gpu::LaunchConfig {
                    grid_dim: (1, width.div_ceil(256) as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            Ok(())
        })
    };
    let mut gate_a = s.alloc_zeros::<bf16>(width)?;
    let mut gate_b = s.alloc_zeros::<bf16>(width)?;
    let mut gate_m = s.alloc_zeros::<bf16>(6 * width)?;
    let mut run_gated = |xv: f32, yv: f32, gv: f32| -> Result<()> {
        s.memcpy_htod(&vec![physical_half(xv, fp16_store); width], &mut gate_a)?;
        s.memcpy_htod(&vec![physical_half(yv, fp16_store); width], &mut gate_b)?;
        let mut mh = vec![physical_half(0.0, fp16_store); 6 * width];
        mh[0] = physical_half(gv, fp16_store);
        s.memcpy_htod(&mh, &mut gate_m)?;
        run_fp16_fault(&k.modulate_fault, s, || unsafe {
            s.launch_builder(&k.gated)
                .arg(&ptr(&gate_a, &device))
                .arg(&ptr(&gate_b, &device))
                .arg(&ptr(&gate_m, &device))
                .arg(&row_index)
                .arg(&1i32)
                .arg(&(width as i32))
                .arg(&((6 * width) as u64))
                .arg(&1u32)
                .launch(crate::backend::gpu::LaunchConfig {
                    grid_dim: (1, width.div_ceil(256) as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            Ok(())
        })
    };
    let mut rope_q = s.alloc_zeros::<bf16>(width)?;
    let mut rope_k = s.alloc_zeros::<bf16>(width)?;
    let mut phases = s.alloc_zeros::<f32>(head_dim)?;
    let mut run_rope = |cos_v: f32| -> Result<()> {
        s.memcpy_htod(&vec![physical_half(1.0, fp16_store); width], &mut rope_q)?;
        s.memcpy_htod(&vec![physical_half(1.0, fp16_store); width], &mut rope_k)?;
        let mut ph = vec![0.0f32; head_dim];
        ph[0] = cos_v;
        s.memcpy_htod(&ph, &mut phases)?;
        k.rope_qk(
            &device,
            ptr(&rope_q, &device),
            ptr(&rope_k, &device),
            &phases,
            1,
        )
    };

    run_cast(65504.0)?;
    run_l2(1.0, 1.0)?;
    run_res(65504.0, 0.0)?;
    run_add_mod(65504.0, 0.0)?;
    run_mod(1.0, 0.0, 0.0)?;
    run_gated(65504.0, 0.0, 1.0)?;
    run_rope(65504.0)?;
    for (label, cast_v, v, a, b, gain) in [
        (
            "pos_overflow",
            65519.0f32,
            65520.0f32,
            65504.0f32,
            32.0f32,
            8192.0f32,
        ),
        (
            "neg_overflow",
            -65519.0,
            -70000.0,
            -65504.0,
            -8192.0,
            -8192.0,
        ),
        ("nan", 65519.0, f32::NAN, 1.0, f32::NAN, f32::NAN),
    ] {
        expect_pixal3d_fp16_fault(fp16_store, label, "Pixal3D vision_ops", run_cast(cast_v))?;
        expect_pixal3d_fp16_fault(fp16_store, label, "Pixal3D norm", run_l2(1.0, gain))?;
        expect_pixal3d_fp16_fault(fp16_store, label, "Pixal3D norm", run_res(a, b))?;
        expect_pixal3d_fp16_fault(fp16_store, label, "Pixal3D modulate", run_add_mod(a, b))?;
        expect_pixal3d_fp16_fault(fp16_store, label, "Pixal3D modulate", run_mod(1.0, b, a))?;
        expect_pixal3d_fp16_fault(fp16_store, label, "Pixal3D modulate", run_gated(a, b, 1.0))?;
        expect_pixal3d_fp16_fault(fp16_store, label, "Pixal3D rope", run_rope(v))?;
    }
    run_cast(65504.0)?;
    run_l2(1.0, 1.0)?;
    run_res(65504.0, 0.0)?;
    run_add_mod(65504.0, 0.0)?;
    run_mod(1.0, 0.0, 0.0)?;
    run_gated(65504.0, 0.0, 1.0)?;
    run_rope(65504.0)?;
    s.synchronize()?;
    Ok(())
}

#[test]
fn pixal3d_bf16_flow_host_encoding_converts_and_checks_range() -> Result<()> {
    let vals = [1.5f32, -0.25, 65280.0, 0.0];
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bf_words = encode_flow_bf16_bytes("blocks.0.self_attn.to_qkv.weight", &bytes, false)?;
    let fp16_words = encode_flow_bf16_bytes("blocks.0.self_attn.to_qkv.weight", &bytes, true)?;
    for (i, &v) in vals.iter().enumerate() {
        ensure!(bf_words[i].to_bits() == bf16::from_f32(v).to_bits());
        ensure!(fp16_words[i].to_bits() == f16::from_f32(v).to_bits());
    }
    let cond_fp16 = <bf16 as FlowElement>::encode_host("flow conditioning", &vals, true)?;
    ensure!(cond_fp16 == fp16_words);
    let cond_f16 = <f16 as FlowElement>::encode_host("flow conditioning", &vals, true)?;
    ensure!(
        cond_f16
            .iter()
            .zip(&vals)
            .all(|(got, &v)| got.to_bits() == f16::from_f32(v).to_bits())
    );
    // The conditioning of a flow is cast from F32 once: where the device stores F16 the word keeps ten
    // mantissa bits (1 + 2^-10 survives, the halfway 1 + 2^-11 ties to even); 65504 is stored and 65519
    // is an error before the rounding, as in the kernels of sm75.
    let ten_bits = 1.0f32 + 2.0f32.powi(-10);
    let cond = <bf16 as FlowElement>::encode_host(
        "flow conditioning",
        &[ten_bits, 1.0 + 2.0f32.powi(-11), 65504.0],
        true,
    )?;
    ensure!(
        cond.iter().map(|w| w.to_bits()).collect::<Vec<_>>() == [0x3C01, 0x3C00, 0x7BFF],
        "the conditioning below sm80 is not the F16 word of the F32 value: {:x?}",
        cond.iter().map(|w| w.to_bits()).collect::<Vec<_>>()
    );
    ensure!(
        <f16 as FlowElement>::encode_host("flow conditioning", &[65504.0], true)?[0].to_bits()
            == 0x7BFF
    );
    ensure!(
        <bf16 as FlowElement>::encode_host("flow conditioning", &[ten_bits], false)?[0].to_bits()
            == bf16::from_f32(ten_bits).to_bits()
    );
    for bad in [65519.0f32, -65519.0, 65536.0, f32::NAN] {
        for err in [
            <bf16 as FlowElement>::encode_host("flow conditioning", &[bad], true).expect_err(
                "a value outside the range of F16 escaped the check of the conditioning of a BF16 flow",
            ),
            <f16 as FlowElement>::encode_host("flow conditioning", &[bad], true).expect_err(
                "a value outside the range of F16 escaped the check of the conditioning of an F16 flow",
            ),
        ] {
            ensure!(
                format!("{err:#}").contains("flow conditioning"),
                "missing conditioning label: {err:#}"
            );
        }
    }
    ensure!(
        <bf16 as FlowElement>::encode_host("flow conditioning", &[f32::NAN], false).is_err(),
        "a non-finite conditioning escaped the BF16 range check"
    );
    for bad in [65519.0f32, 65536.0, -70000.0, f32::NAN, f32::INFINITY] {
        let bad_bytes = bad.to_le_bytes();
        let err = encode_flow_bf16_bytes("blocks.0.fc1.weight", &bad_bytes, true)
            .expect_err("out-of-range F32 weight escaped sm75 range check");
        ensure!(
            format!("{err:#}").contains("blocks.0.fc1.weight"),
            "missing tensor name: {err:#}"
        );
    }
    ensure!(
        encode_flow_bf16_bytes("blocks.0.fc1.weight", &65519.0f32.to_le_bytes(), false)?[0]
            .to_bits()
            == bf16::from_f32(65519.0).to_bits()
    );
    ensure!(encode_flow_bf16_bytes("blocks.0.fc1.weight", &f32::NAN.to_le_bytes(), false).is_err());
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a GPU window"]
fn pixal3d_bf16_stored_half_controls_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let fp16_store = device.info.arch.fp16_stored_half();
    let spec = hi3d_flow_spec(64);
    let k = Kernels::load::<bf16>(&device, &spec)?;
    let ops = PixalOps::load(&device)?;
    let width = 256usize;
    let decode = |w: bf16| -> f32 {
        if fp16_store {
            f16::from_bits(w.to_bits()).to_f32()
        } else {
            w.to_f32()
        }
    };

    // 1. Kernels::norm with T = bf16: stored-half word format + FP16 store fault latch.
    let norm_in_f32: Vec<f32> = (0..width)
        .map(|i| if i % 2 == 0 { 1.0 } else { 3.0 })
        .collect();
    let norm_x = s.clone_htod(&encode_flow_bf16_host("norm_in", &norm_in_f32, fp16_store)?)?;
    let norm_y = s.alloc_zeros::<bf16>(width)?;
    let norm_w = s.clone_htod(&vec![2.0f32; width])?;
    let mut norm_b = s.clone_htod(&vec![0.5f32; width])?;
    k.norm(
        &device,
        ptr(&norm_x, &device),
        ptr(&norm_y, &device),
        [1, width],
        [ptr(&norm_w, &device), ptr(&norm_b, &device)],
        (1e-6, false),
    )?;
    let got_norm = s.clone_dtoh(&norm_y)?;
    for (i, &word) in got_norm.iter().enumerate() {
        let want = if i % 2 == 0 { -1.5f32 } else { 2.5f32 };
        let diff = (decode(word) - want).abs();
        ensure!(
            diff <= 1e-2,
            "Kernels::norm word mismatch at {i}: got={} ({:#06x}) want={want}",
            decode(word),
            word.to_bits()
        );
    }
    let mut run_norm_bias = |bias: f32| -> Result<()> {
        s.memcpy_htod(&vec![bias; width], &mut norm_b)?;
        k.norm(
            &device,
            ptr(&norm_x, &device),
            ptr(&norm_y, &device),
            [1, width],
            [ptr(&norm_w, &device), ptr(&norm_b, &device)],
            (1e-6, false),
        )
    };
    run_norm_bias(65500.0)?;
    for (label, bias) in [
        ("norm_pos_overflow", 65520.0f32),
        ("norm_neg_overflow", -70000.0),
        ("norm_nan", f32::NAN),
    ] {
        if label == "norm_nan" && !fp16_store {
            continue;
        }
        expect_pixal3d_fp16_fault(fp16_store, label, "Pixal3D q38_common", run_norm_bias(bias))?;
    }
    run_norm_bias(0.5)?;

    // 2. Kernels::gelu with T = bf16: stored-half word format + FP16 store fault latch.
    let gelu_in = encode_flow_bf16_host("gelu_in", &vec![1.0f32; width], fp16_store)?;
    let mut gelu_buf = s.clone_htod(&gelu_in)?;
    k.gelu(&device, ptr(&gelu_buf, &device), 1, width)?;
    let got_gelu = s.clone_dtoh(&gelu_buf)?;
    let want_gelu = 0.5f32 * 1.0 * (1.0 + (0.797_884_6_f32 * (1.0 + 0.044715f32)).tanh());
    for (i, &word) in got_gelu.iter().enumerate() {
        let diff = (decode(word) - want_gelu).abs();
        ensure!(
            diff <= 1e-2,
            "Kernels::gelu word mismatch at {i}: got={} ({:#06x}) want={want_gelu}",
            decode(word),
            word.to_bits()
        );
    }
    if fp16_store {
        s.memcpy_htod(
            &vec![bf16::from_bits(f16::NAN.to_bits()); width],
            &mut gelu_buf,
        )?;
        expect_pixal3d_fp16_fault(
            fp16_store,
            "gelu_nan",
            "Pixal3D q38_common",
            k.gelu(&device, ptr(&gelu_buf, &device), 1, width),
        )?;
        s.memcpy_htod(&gelu_in, &mut gelu_buf)?;
        k.gelu(&device, ptr(&gelu_buf, &device), 1, width)?;
    }

    // 3. Flow::<bf16>::cast_conditioning (downcast_f32_to_flow): stored-half + fault latch.
    let cond_vals: Vec<f32> = (0..width)
        .map(|i| match i % 4 {
            0 => 1.5,
            1 => -0.25,
            2 => 65504.0,
            _ => 0.125,
        })
        .collect();
    let cond_in = s.clone_htod(&cond_vals)?;
    let cond_out = downcast_f32_to_flow::<bf16>(&device, &ops, &cond_in)?;
    let got_cond = s.clone_dtoh(&cond_out)?;
    for (i, (&word, &v)) in got_cond.iter().zip(&cond_vals).enumerate() {
        let want_bits = if fp16_store {
            f16::from_f32(v).to_bits()
        } else {
            bf16::from_f32(v).to_bits()
        };
        ensure!(
            word.to_bits() == want_bits,
            "cast_conditioning word mismatch at {i}: got={:#06x} want={want_bits:#06x}",
            word.to_bits()
        );
    }
    if fp16_store {
        for (label, v) in [
            ("cast_mid_overflow", 65519.0f32),
            ("cast_neg_overflow", -70000.0),
            ("cast_nan", f32::NAN),
        ] {
            let bad = s.clone_htod(&vec![v; width])?;
            expect_pixal3d_fp16_fault(
                fp16_store,
                label,
                "Pixal3D vision ops",
                downcast_f32_to_flow::<bf16>(&device, &ops, &bad).map(|_| ()),
            )?;
        }
        let _ = downcast_f32_to_flow::<bf16>(&device, &ops, &cond_in)?;
    }
    s.synchronize()?;
    println!("PIXAL3D_BF16_STORED_HALF_CONTROLS PASS fp16_store={fp16_store}");
    Ok(())
}

#[cfg(feature = "cuda")]
struct BlockRefInputs<'a> {
    hidden0: &'a [f32],
    cond: &'a [f32],
    mods: &'a [f32],
    block_mod: &'a [f32],
    phases: &'a [f32],
    norm2: (&'a [f32], &'a [f32]),
    gammas: [&'a [f32]; 4],
    linears: [(&'a [f32], &'a [f32]); 7],
}

#[cfg(feature = "cuda")]
fn cpu_f32_flow_block_reference(shape: [usize; 5], inp: &BlockRefInputs<'_>) -> Vec<f32> {
    let [rows, cond_rows, heads, dim, ff] = shape;
    let BlockRefInputs {
        hidden0,
        cond,
        mods,
        block_mod,
        phases,
        norm2,
        gammas,
        linears,
    } = *inp;
    let h = heads * dim;
    let ln = |x: &[f32], n: usize, w: Option<&[f32]>, b: Option<&[f32]>| -> Vec<f32> {
        let mut out = vec![0f32; n * h];
        for r in 0..n {
            let row = &x[r * h..(r + 1) * h];
            let mean = row.iter().copied().sum::<f32>() / h as f32;
            let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / h as f32;
            let inv = 1.0f32 / (var + 1e-6f32).sqrt();
            for c in 0..h {
                let mut v = (row[c] - mean) * inv;
                if let (Some(w), Some(b)) = (w, b) {
                    v = v * w[c] + b[c];
                }
                out[r * h + c] = v;
            }
        }
        out
    };
    let linear =
        |x: &[f32], n: usize, out_w: usize, in_w: usize, wb: (&[f32], &[f32])| -> Vec<f32> {
            let mut y = vec![0f32; n * out_w];
            for r in 0..n {
                for o in 0..out_w {
                    let mut acc = wb.1[o];
                    for k in 0..in_w {
                        acc += x[r * in_w + k] * wb.0[o * in_w + k];
                    }
                    y[r * out_w + o] = acc;
                }
            }
            y
        };
    let l2 = |x: &[f32], n: usize, g: &[f32]| -> Vec<f32> {
        let mut y = vec![0f32; n * h];
        let scale = (dim as f32).sqrt();
        for r in 0..n {
            for hd in 0..heads {
                let base = r * h + hd * dim;
                let ssq: f32 = x[base..base + dim].iter().map(|&v| v * v).sum();
                let denom = ssq.sqrt().max(1e-12f32);
                for d in 0..dim {
                    y[base + d] = (x[base + d] / denom) * g[hd * dim + d] * scale;
                }
            }
        }
        y
    };
    let rope = |x: &mut [f32], n: usize| {
        for r in 0..n {
            for hd in 0..heads {
                let base = r * h + hd * dim;
                for p in 0..dim / 2 {
                    let c = phases[r * dim + 2 * p];
                    let s = phases[r * dim + 2 * p + 1];
                    let a = x[base + 2 * p];
                    let b = x[base + 2 * p + 1];
                    x[base + 2 * p] = a * c - b * s;
                    x[base + 2 * p + 1] = a * s + b * c;
                }
            }
        }
    };
    let sdpa = |q: &[f32], k: &[f32], v: &[f32], qn: usize, kn: usize| -> Vec<f32> {
        let mut out = vec![0f32; qn * h];
        let scale = 1.0f32 / (dim as f32).sqrt();
        for hd in 0..heads {
            for qr in 0..qn {
                let qrow = &q[qr * h + hd * dim..qr * h + (hd + 1) * dim];
                let mut scores = vec![0f32; kn];
                let mut max_s = f32::NEG_INFINITY;
                for kr in 0..kn {
                    let krow = &k[kr * h + hd * dim..kr * h + (hd + 1) * dim];
                    let dot: f32 = qrow.iter().zip(krow).map(|(&a, &b)| a * b).sum::<f32>() * scale;
                    scores[kr] = dot;
                    max_s = max_s.max(dot);
                }
                let mut sum = 0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum += *s;
                }
                for kr in 0..kn {
                    let p = scores[kr] / sum;
                    let vrow = &v[kr * h + hd * dim..kr * h + (hd + 1) * dim];
                    for d in 0..dim {
                        out[qr * h + hd * dim + d] += p * vrow[d];
                    }
                }
            }
        }
        out
    };
    let bm: Vec<f32> = mods.iter().zip(block_mod).map(|(&a, &b)| a + b).collect();
    let mut hidden = hidden0.to_vec();

    // Self-attention branch.
    let mut norm = ln(&hidden, rows, None, None);
    for r in 0..rows {
        for c in 0..h {
            norm[r * h + c] = norm[r * h + c] * (1.0 + bm[h + c]) + bm[c];
        }
    }
    let qkv = linear(&norm, rows, 3 * h, h, linears[0]);
    let mut q = vec![0f32; rows * h];
    let mut k = vec![0f32; rows * h];
    let mut v = vec![0f32; rows * h];
    for r in 0..rows {
        q[r * h..(r + 1) * h].copy_from_slice(&qkv[r * 3 * h..r * 3 * h + h]);
        k[r * h..(r + 1) * h].copy_from_slice(&qkv[r * 3 * h + h..r * 3 * h + 2 * h]);
        v[r * h..(r + 1) * h].copy_from_slice(&qkv[r * 3 * h + 2 * h..r * 3 * h + 3 * h]);
    }
    let mut q = l2(&q, rows, gammas[0]);
    let mut k = l2(&k, rows, gammas[1]);
    rope(&mut q, rows);
    rope(&mut k, rows);
    let attn = sdpa(&q, &k, &v, rows, rows);
    let proj = linear(&attn, rows, h, h, linears[1]);
    for r in 0..rows {
        for c in 0..h {
            hidden[r * h + c] += bm[2 * h + c] * proj[r * h + c];
        }
    }

    // Cross-attention branch.
    let norm = ln(&hidden, rows, Some(norm2.0), Some(norm2.1));
    let cq = linear(&norm, rows, h, h, linears[2]);
    let ckv = linear(cond, cond_rows, 2 * h, h, linears[3]);
    let mut ck = vec![0f32; cond_rows * h];
    let mut cv = vec![0f32; cond_rows * h];
    for r in 0..cond_rows {
        ck[r * h..(r + 1) * h].copy_from_slice(&ckv[r * 2 * h..r * 2 * h + h]);
        cv[r * h..(r + 1) * h].copy_from_slice(&ckv[r * 2 * h + h..r * 2 * h + 2 * h]);
    }
    let cq = l2(&cq, rows, gammas[2]);
    let ck = l2(&ck, cond_rows, gammas[3]);
    let cross_attn = sdpa(&cq, &ck, &cv, rows, cond_rows);
    let proj = linear(&cross_attn, rows, h, h, linears[4]);
    for i in 0..rows * h {
        hidden[i] += proj[i];
    }

    // MLP branch.
    let mut norm = ln(&hidden, rows, None, None);
    for r in 0..rows {
        for c in 0..h {
            norm[r * h + c] = norm[r * h + c] * (1.0 + bm[4 * h + c]) + bm[3 * h + c];
        }
    }
    let mut ff_val = linear(&norm, rows, ff, h, linears[5]);
    for x in &mut ff_val {
        let inner = 0.797_884_6_f32 * (*x + 0.044715f32 * *x * *x * *x);
        *x = 0.5f32 * *x * (1.0f32 + inner.tanh());
    }
    let proj = linear(&ff_val, rows, h, ff, linears[6]);
    for r in 0..rows {
        for c in 0..h {
            hidden[r * h + c] += bm[5 * h + c] * proj[r * h + c];
        }
    }
    hidden
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a GPU window"]
fn pixal3d_trellis2_bf16_block_matches_f32_reference_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let fp16_store = device.info.arch.fp16_stored_half();
    let (rows, cond_rows, heads, dim, ff) = (16usize, 5usize, 4usize, 128usize, 1024usize);
    let h = heads * dim;
    let spec = FlowSpec {
        resolution: 16,
        in_channels: 8,
        out_channels: 8,
        model_channels: h,
        cond_channels: h,
        num_blocks: 1,
        num_heads: heads,
        mlp_ratio: ff as f64 / h as f64,
        pe_mode: "rope".into(),
        share_mod: true,
        qk_rms_norm: true,
        qk_rms_norm_cross: true,
        image_attn_mode: "full".into(),
        dtype: "bfloat16".into(),
        proj_in_channels: None,
    };
    let ops = Ops::new(&device.ctx)?;
    struct TempDir(std::path::PathBuf);
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let rt = TempDir(std::env::temp_dir().join(format!(
        "ff-t2-bf16-block-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    )));
    std::fs::create_dir_all(&rt.0)?;
    let mut blas = Blas::new(
        &device,
        &ops,
        &rt.0,
        Rc::new(Closure::new(true, "bf16 block test".into())),
    )?;
    let k = Kernels::load::<bf16>(&device, &spec)?;
    let pixal_ops = PixalOps::load(&device)?;

    let synth = |seed: usize, len: usize, scale: f32| -> Vec<f32> {
        (0..len)
            .map(|i| {
                let p = ((seed * 131 + i * 37 + (i / 17) * 19) % 97) as f32;
                (p / 48.0 - 1.0) * scale
            })
            .collect()
    };
    let hidden0 = synth(1, rows * h, 0.75);
    let cond_f32 = synth(2, cond_rows * h, 0.75);
    let mods_f32 = synth(3, 6 * h, 0.35);
    let block_mod_f32 = synth(4, 6 * h, 0.25);
    let norm2_w = synth(5, h, 0.4)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect::<Vec<_>>();
    let norm2_b = synth(6, h, 0.2);
    let gammas_f32: [Vec<f32>; 4] =
        std::array::from_fn(|g| synth(7 + g, h, 0.3).into_iter().map(|v| 1.0 + v).collect());
    let mut phases_f32 = vec![0f32; rows * dim];
    for r in 0..rows {
        for p in 0..dim / 2 {
            let ang = (r as f32 + 1.0) * (p as f32 + 1.0) * 0.031;
            phases_f32[r * dim + 2 * p] = ang.cos();
            phases_f32[r * dim + 2 * p + 1] = ang.sin();
        }
    }
    let shapes = [
        (3 * h, h),
        (h, h),
        (h, h),
        (2 * h, h),
        (h, h),
        (ff, h),
        (h, ff),
    ];
    let linear_host: Vec<(Vec<f32>, Vec<f32>)> = shapes
        .iter()
        .enumerate()
        .map(|(idx, &(o, i))| {
            let scale = 0.6 / (i as f32).sqrt();
            (
                synth(20 + idx * 2, o * i, scale),
                synth(21 + idx * 2, o, 0.1),
            )
        })
        .collect();
    let reference = cpu_f32_flow_block_reference(
        [rows, cond_rows, heads, dim, ff],
        &BlockRefInputs {
            hidden0: &hidden0,
            cond: &cond_f32,
            mods: &mods_f32,
            block_mod: &block_mod_f32,
            phases: &phases_f32,
            norm2: (&norm2_w, &norm2_b),
            gammas: [
                &gammas_f32[0],
                &gammas_f32[1],
                &gammas_f32[2],
                &gammas_f32[3],
            ],
            linears: std::array::from_fn(|i| {
                (linear_host[i].0.as_slice(), linear_host[i].1.as_slice())
            }),
        },
    );

    let names = [
        "qkv",
        "self_out",
        "cross_q",
        "cross_kv",
        "cross_out",
        "fc1",
        "fc2",
    ];
    let mut bf_w: FlowWeights<bf16> = BTreeMap::new();
    for (idx, name) in names.iter().enumerate() {
        let w_bytes: Vec<u8> = linear_host[idx]
            .0
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let b_bytes: Vec<u8> = linear_host[idx]
            .1
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        bf_w.insert(
            format!("{name}.weight"),
            s.clone_htod(&encode_flow_bf16_bytes(
                &format!("{name}.weight"),
                &w_bytes,
                fp16_store,
            )?)?,
        );
        bf_w.insert(
            format!("{name}.bias"),
            s.clone_htod(&encode_flow_bf16_bytes(
                &format!("{name}.bias"),
                &b_bytes,
                fp16_store,
            )?)?,
        );
    }
    let linears: [Linear<bf16>; 7] = std::array::from_fn(|i| {
        Linear::bind(&bf_w, &device, names[i], [shapes[i].0, shapes[i].1]).unwrap()
    });
    for (i, &l) in linears.iter().enumerate() {
        let r = if i == 3 { cond_rows } else { rows };
        if i >= 5 {
            blas.prepare_biased_reference(
                r as u32,
                l.weight.shape[0],
                l.weight.shape[1],
                l.bias,
                LinearBiasMode::BeforeOutputRound,
            )?;
        } else {
            l.prepare(&mut blas, r)?;
        }
    }

    let mut flash = Flash::new(s.clone(), rows, heads, heads, dim)?;
    let cross_geom = [
        heads as u32,
        rows as u32,
        cond_rows as u32,
        dim as u32,
        dim as u32,
    ];
    let cross = F32Attention::new(
        s.clone(),
        cross_geom,
        F32Attention::required_bytes(cross_geom)?,
    )?;

    let hidden_f32_dev = s.clone_htod(&hidden0)?;
    let mods_f32_dev = s.clone_htod(&mods_f32)?;
    let block_mod_dev = s.clone_htod(&block_mod_f32)?;
    let norm2_w_dev = s.clone_htod(&norm2_w)?;
    let norm2_b_dev = s.clone_htod(&norm2_b)?;
    let gammas_dev: [CudaSlice<f32>; 4] = [
        s.clone_htod(&gammas_f32[0])?,
        s.clone_htod(&gammas_f32[1])?,
        s.clone_htod(&gammas_f32[2])?,
        s.clone_htod(&gammas_f32[3])?,
    ];
    let phases_dev = s.clone_htod(&phases_f32)?;
    let cond_f32_dev = s.clone_htod(&cond_f32)?;
    let cond_dev = downcast_f32_to_flow::<bf16>(&device, &pixal_ops, &cond_f32_dev)?;

    let row_index = s.alloc_zeros::<u32>(rows)?;
    let hidden = s.alloc_zeros::<bf16>(rows * h)?;
    let norm = s.alloc_zeros::<bf16>(rows * h)?;
    let projected = s.alloc_zeros::<bf16>(rows * h)?;
    let qkv = s.alloc_zeros::<bf16>(rows * 3 * h)?;
    let q = s.alloc_zeros::<bf16>(rows * h)?;
    let key = s.alloc_zeros::<bf16>(rows * h)?;
    let v = s.alloc_zeros::<bf16>(rows * h)?;
    let kn = s.alloc_zeros::<bf16>(rows * h)?;
    let mut attention = s.alloc_zeros::<bf16>(rows * h)?;
    let ff_buf = s.alloc_zeros::<bf16>(rows * ff)?;
    let cross_kv = s.alloc_zeros::<bf16>(cond_rows * 2 * h)?;
    let cross_k = s.alloc_zeros::<bf16>(cond_rows * h)?;
    let cross_kn = s.alloc_zeros::<bf16>(cond_rows * h)?;
    let cross_v = s.alloc_zeros::<bf16>(cond_rows * h)?;
    let cross_q32 = s.alloc_zeros::<f32>(rows * h)?;
    let cross_k32 = s.alloc_zeros::<f32>(cond_rows * h)?;
    let cross_v32 = s.alloc_zeros::<f32>(cond_rows * h)?;
    let cross_out32 = s.alloc_zeros::<f32>(rows * h)?;
    let mods_dev = s.alloc_zeros::<bf16>(6 * h)?;
    let bm = s.alloc_zeros::<bf16>(6 * h)?;
    let out_f32 = s.alloc_zeros::<f32>(rows * h)?;

    let batch = begin_fp16_batch(fp16_store, s)?;
    k.cast(
        &device,
        ptr(&hidden_f32_dev, &device),
        ptr(&hidden, &device),
        rows * h,
    )?;
    k.cast(
        &device,
        ptr(&mods_f32_dev, &device),
        ptr(&mods_dev, &device),
        6 * h,
    )?;
    k.add_modulation(
        &device,
        ptr(&mods_dev, &device),
        ptr(&block_mod_dev, &device),
        ptr(&bm, &device),
        6 * h,
    )?;

    let run_mod = |values: u64, part: usize| -> Result<()> {
        let shift = ptr(&bm, &device) + (part * h * size_of::<bf16>()) as u64;
        let scale = shift + (h * size_of::<bf16>()) as u64;
        run_fp16_fault(&k.modulate_fault, s, || unsafe {
            s.launch_builder(&k.modulate)
                .arg(&values)
                .arg(&shift)
                .arg(&scale)
                .arg(&row_index)
                .arg(&values)
                .arg(&(rows as i32))
                .arg(&(h as i32))
                .arg(&((6 * h) as u64))
                .arg(&1u32)
                .launch(LaunchConfig {
                    grid_dim: (rows as u32, h.div_ceil(256) as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            Ok(())
        })
    };
    let run_gated = |values: u64, part: usize| -> Result<()> {
        let gate = ptr(&bm, &device) + (part * h * size_of::<bf16>()) as u64;
        run_fp16_fault(&k.modulate_fault, s, || unsafe {
            s.launch_builder(&k.gated)
                .arg(&hidden)
                .arg(&values)
                .arg(&gate)
                .arg(&row_index)
                .arg(&(rows as i32))
                .arg(&(h as i32))
                .arg(&((6 * h) as u64))
                .arg(&1u32)
                .launch(LaunchConfig {
                    grid_dim: (rows as u32, h.div_ceil(256) as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            Ok(())
        })
    };

    k.norm(
        &device,
        ptr(&hidden, &device),
        ptr(&norm, &device),
        [rows, h],
        [0, 0],
        (1e-6, false),
    )?;
    run_mod(ptr(&norm, &device), 0)?;
    linears[0].run(&blas, rows, ptr(&norm, &device), ptr(&qkv, &device))?;
    k.unpack(
        &device,
        ptr(&qkv, &device),
        [ptr(&q, &device), ptr(&key, &device), ptr(&v, &device)],
        rows,
        3,
    )?;
    k.l2(
        &device,
        ptr(&q, &device),
        ptr(&q, &device),
        ptr(&gammas_dev[0], &device),
        rows,
        false,
    )?;
    k.l2(
        &device,
        ptr(&key, &device),
        ptr(&kn, &device),
        ptr(&gammas_dev[1], &device),
        rows,
        true,
    )?;
    k.rope_qk(
        &device,
        ptr(&q, &device),
        ptr(&kn, &device),
        &phases_dev,
        rows,
    )?;
    <bf16 as FlowElement>::attention(
        &mut flash,
        &q,
        &kn,
        &v,
        &mut attention,
        Shape {
            rows,
            start: 0,
            capacity: rows,
            q_heads: heads,
            kv_heads: heads,
            head_dim: dim,
            causal: false,
            window_left: None,
        },
        [0, 0],
    )?;
    linears[1].run(
        &blas,
        rows,
        ptr(&attention, &device),
        ptr(&projected, &device),
    )?;
    run_gated(ptr(&projected, &device), 2)?;

    k.norm(
        &device,
        ptr(&hidden, &device),
        ptr(&norm, &device),
        [rows, h],
        [ptr(&norm2_w_dev, &device), ptr(&norm2_b_dev, &device)],
        (1e-6, false),
    )?;
    linears[2].run(&blas, rows, ptr(&norm, &device), ptr(&q, &device))?;
    linears[3].run(
        &blas,
        cond_rows,
        ptr(&cond_dev, &device),
        ptr(&cross_kv, &device),
    )?;
    k.unpack(
        &device,
        ptr(&cross_kv, &device),
        [0, ptr(&cross_k, &device), ptr(&cross_v, &device)],
        cond_rows,
        2,
    )?;
    k.l2(
        &device,
        ptr(&q, &device),
        ptr(&q, &device),
        ptr(&gammas_dev[2], &device),
        rows,
        false,
    )?;
    k.l2(
        &device,
        ptr(&cross_k, &device),
        ptr(&cross_kn, &device),
        ptr(&gammas_dev[3], &device),
        cond_rows,
        true,
    )?;
    k.upcast(
        &device,
        ptr(&q, &device),
        ptr(&cross_q32, &device),
        rows * h,
    )?;
    k.upcast(
        &device,
        ptr(&cross_kn, &device),
        ptr(&cross_k32, &device),
        cond_rows * h,
    )?;
    k.upcast(
        &device,
        ptr(&cross_v, &device),
        ptr(&cross_v32, &device),
        cond_rows * h,
    )?;
    let q32 = view(
        &cross_q32,
        s,
        0,
        [heads as u32, rows as u32, dim as u32],
        [dim as u64, h as u64, 1],
    )?;
    let k32 = dense(
        &cross_k32,
        &device,
        [heads as u32, cond_rows as u32, dim as u32],
    )?;
    let v32 = dense(
        &cross_v32,
        &device,
        [heads as u32, cond_rows as u32, dim as u32],
    )?;
    let c_out32 = view(
        &cross_out32,
        s,
        0,
        [heads as u32, rows as u32, dim as u32],
        [dim as u64, h as u64, 1],
    )?;
    cross.run(
        &blas,
        q32,
        k32,
        v32,
        &mut TensorMut(c_out32),
        F32Mask {
            causal: false,
            valid_keys: cond_rows as u32,
            query_base: 0,
            window: 0,
        },
    )?;
    k.cast(
        &device,
        ptr(&cross_out32, &device),
        ptr(&attention, &device),
        rows * h,
    )?;
    linears[4].run(
        &blas,
        rows,
        ptr(&attention, &device),
        ptr(&projected, &device),
    )?;
    k.residual(
        &device,
        ptr(&hidden, &device),
        ptr(&projected, &device),
        rows * h,
    )?;

    k.norm(
        &device,
        ptr(&hidden, &device),
        ptr(&norm, &device),
        [rows, h],
        [0, 0],
        (1e-6, false),
    )?;
    run_mod(ptr(&norm, &device), 3)?;
    linears[5].run(&blas, rows, ptr(&norm, &device), ptr(&ff_buf, &device))?;
    k.gelu(&device, ptr(&ff_buf, &device), rows, ff)?;
    linears[6].run(&blas, rows, ptr(&ff_buf, &device), ptr(&projected, &device))?;
    run_gated(ptr(&projected, &device), 5)?;
    k.upcast(
        &device,
        ptr(&hidden, &device),
        ptr(&out_f32, &device),
        rows * h,
    )?;
    batch.finish()?;

    let got = s.clone_dtoh(&out_f32)?;
    let raw_words = s.clone_dtoh(&hidden)?;
    let decoded: Vec<f32> = raw_words
        .iter()
        .map(|w| {
            if fp16_store {
                f16::from_bits(w.to_bits()).to_f32()
            } else {
                w.to_f32()
            }
        })
        .collect();
    ensure!(
        decoded == got,
        "stored-half capture decode differs from upcast"
    );

    // Frozen 2026-12-13 from sm_89 RTX 4090 BF16 floor against F32 CPU reference (factor 3.0).
    const FLOOR_MAX_ABS: f64 = 1.056_290e-2;
    const FLOOR_RMSE: f64 = 2.051_624e-3;
    const MAX_ABS_BOUND: f64 = 3.0 * FLOOR_MAX_ABS;
    const RMSE_BOUND: f64 = 3.0 * FLOOR_RMSE;

    let mut max_abs = 0f64;
    let mut sum_sq = 0f64;
    let mut wrong_format_max_abs = 0f64;
    for ((&g, &w), &r) in got.iter().zip(&raw_words).zip(&reference) {
        ensure!(g.is_finite(), "non-finite block output");
        let d = (f64::from(g) - f64::from(r)).abs();
        max_abs = max_abs.max(d);
        sum_sq += d * d;
        let wrong = if fp16_store {
            w.to_f32()
        } else {
            f16::from_bits(w.to_bits()).to_f32()
        };
        if wrong.is_finite() {
            wrong_format_max_abs =
                wrong_format_max_abs.max((f64::from(wrong) - f64::from(r)).abs());
        } else {
            wrong_format_max_abs = f64::INFINITY;
        }
    }
    let rmse = (sum_sq / reference.len() as f64).sqrt();
    let pass = max_abs <= MAX_ABS_BOUND && rmse <= RMSE_BOUND;
    println!(
        "{} PIXAL3D_TRELLIS2_BF16_BLOCK fp16_store={fp16_store} max_abs={max_abs:.6e} max_abs_bound={MAX_ABS_BOUND:.6e} rmse={rmse:.6e} rmse_bound={RMSE_BOUND:.6e} floor_4090_max_abs={FLOOR_MAX_ABS:.6e} floor_4090_rmse={FLOOR_RMSE:.6e} factor=3 wrong_format_max_abs={wrong_format_max_abs:.6e}",
        if pass { "PASS" } else { "DEFECT" }
    );
    ensure!(
        pass,
        "BF16/stored-half block exceeded frozen F32 reference bound"
    );
    ensure!(
        wrong_format_max_abs > MAX_ABS_BOUND,
        "opposite half-format control did not exceed bound"
    );
    Ok(())
}
