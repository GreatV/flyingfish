use super::*;
use crate::backend::gpu::DevicePtr;
use crate::backend::gpu::contracts::view;
use crate::test_support::tensor;
use anyhow::Context;

#[test]
fn fp4_pack_and_lookup_bounds() -> Result<()> {
    for block in [16, 32] {
        let v = Fp4PackViews {
            input: tensor(0x10000, [5, 512])?,
            codes: tensor(0x20000, [5, 256])?,
            scales: tensor(0x30000, [5, 512 / block])?,
            sequence: SeqRef { ptr: 0x40000 },
        };
        assert_eq!(geometry(v, block, 2)?, (5, 512, 5));
        assert!(
            geometry(
                Fp4PackViews {
                    codes: tensor(0x10000, [5, 256])?,
                    ..v
                },
                block,
                1
            )
            .is_err()
        );
        assert!(
            geometry(
                Fp4PackViews {
                    scales: tensor(0x30000, [5, 512 / block + 1])?,
                    ..v
                },
                block,
                1
            )
            .is_err()
        );
        assert!(geometry(v, block, 0).is_err());
    }
    let lv = Fp8LookupViews {
        records: tensor(0x100000, [5, 24, 264])?,
        codes: tensor(0x200000, [5, 6144])?,
        scales: tensor(0x300000, [5, 192])?,
        sequence: SeqRef { ptr: 0x400000 },
    };
    assert_eq!(lookup_geometry(lv)?, (5, 24, 256, 120));
    assert!(
        lookup_geometry(Fp8LookupViews {
            codes: tensor(0x100000, [5, 6144])?,
            ..lv
        })
        .is_err()
    );
    assert!(
        lookup_geometry(Fp8LookupViews {
            scales: tensor(0x300000, [5, 191])?,
            ..lv
        })
        .is_err()
    );
    Ok(())
}

#[derive(serde::Deserialize)]
struct Bytes {
    bytes: Vec<u8>,
}
#[derive(serde::Deserialize)]
struct Native {
    codes: Bytes,
    scales: Bytes,
}
#[derive(serde::Deserialize)]
struct Cell {
    rows: usize,
    width: usize,
    block: u32,
    pattern: String,
    input: Bytes,
    runs: Vec<Native>,
}
#[derive(serde::Deserialize)]
struct Fixture {
    reference_only: bool,
    cases: Vec<Cell>,
}

fn gate_cell(
    ctx: &Arc<CudaContext>,
    cell: &Cell,
    graph: bool,
    group: u32,
    storage: Dtype,
) -> Result<bool> {
    let stream = ctx.new_stream()?;
    let capacity = cell.rows + 1;
    ensure!(
        cell.input.bytes.len() == cell.rows * cell.width * 2 && !cell.runs.is_empty(),
        "FP4 fixture input extent"
    );
    let pad = usize::from(!cell.width.is_multiple_of(64)) * 16;
    let mut host = vec![bf16::NAN; pad / 2];
    host.extend(
        cell.input
            .bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| bf16::from_bits(u16::from_le_bytes(*pair))),
    );
    host.resize(pad / 2 + capacity * cell.width, bf16::NAN);
    let mut input = stream.clone_htod(&host)?;
    let code_count = pad + capacity * cell.width / 2;
    let scale_count = pad + capacity * cell.width / cell.block as usize;
    let mut codes = stream.clone_htod(&vec![0xa5u8; code_count + 16])?;
    let mut scales = stream.clone_htod(&vec![0xa5u8; scale_count + 16])?;
    let prefix = i32::from(group == 2);
    let valid = cell.rows as i32 * group as i32 - prefix;
    let mut metadata = stream.clone_htod(&[
        prefix,
        valid,
        prefix + valid,
        2 * capacity as i32 + 4,
        1,
        0,
        0,
        0,
    ])?;
    let pointer = metadata.device_ptr(&stream).0;
    let views = Fp4PackViews {
        input: view(
            &input,
            &stream,
            pad / 2,
            [capacity as u32, cell.width as u32],
            [cell.width as u64, 1],
        )?,
        codes: view(
            &codes,
            &stream,
            pad,
            [capacity as u32, cell.width as u32 / 2],
            [cell.width as u64 / 2, 1],
        )?,
        scales: view(
            &scales,
            &stream,
            pad,
            [capacity as u32, cell.width as u32 / cell.block],
            [cell.width as u64 / u64::from(cell.block), 1],
        )?,
        sequence: SeqRef { ptr: pointer },
    };
    let plan = Fp4PackPlan::with_input_storage(ctx, views, cell.block, group, storage)?;
    if storage == Dtype::F16 {
        ensure!(
            Fp4PackPlan::new(ctx, views, cell.block, group).is_err(),
            "unverified FP16 producer accepted"
        );
    }
    if cell.pattern == "physical-rotary" {
        let rows = i32::try_from(cell.rows)?;
        let heads = if cell.width == 4096 { 32i32 } else { 1 };
        let width = i32::try_from(cell.width)? / heads;
        let angles = stream.clone_htod(&[0.0f32, 1.0].repeat(cell.rows * 32))?;
        let symbol = if storage == Dtype::F16 {
            "rope_pair_tail_f16"
        } else {
            "rope_pair_tail"
        };
        let rotate = cubin::module(ctx, "rope")?.load_function(symbol)?;
        let tail = 64i32;
        let rotary_heads = 1i32;
        unsafe {
            let mut launch = stream.launch_builder(&rotate);
            launch
                .arg(&views.input.ptr)
                .arg(&angles)
                .arg(&rows)
                .arg(&heads)
                .arg(&width)
                .arg(&tail);
            if storage == Dtype::F16 {
                launch.arg(&rotary_heads);
            }
            launch.launch(LaunchConfig {
                grid_dim: ((rows as u32 * heads as u32 * 32).div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
    }
    let captured = if graph {
        Some(crate::backend::gpu::testing::capture(&stream, || {
            plan.run(&stream)?;
            Ok(())
        })?)
    } else {
        None
    };
    let execute = || -> Result<()> {
        if let Some(g) = &captured {
            g.launch()?;
        } else {
            plan.run(&stream)?;
        }
        Ok(())
    };
    execute()?;
    #[cfg(feature = "cuda")]
    if cell.pattern == "trap" {
        use cudarc::driver::sys::CUresult;
        use std::io::Write;
        let error = stream
            .synchronize()
            .expect_err("nonfinite FP4 input accepted");
        ensure!(
            matches!(
                error.0,
                CUresult::CUDA_ERROR_ILLEGAL_INSTRUCTION | CUresult::CUDA_ERROR_LAUNCH_FAILED
            ),
            "unrelated CUDA error {error:?}"
        );
        println!("FP4_NONFINITE_REJECTED");
        std::io::stdout().flush()?;
        std::process::exit(0);
    }
    let c = stream.clone_dtoh(&codes)?;
    let s = stream.clone_dtoh(&scales)?;
    ensure!(
        c[..pad].iter().chain(&s[..pad]).all(|&x| x == 0xa5),
        "FP4 leading guard"
    );
    let (c, s) = (&c[pad..], &s[pad..]);
    let reference = &cell.runs[0];
    ensure!(
        reference.codes.bytes.len() == cell.rows * cell.width / 2
            && reference.scales.bytes.len() == cell.rows * cell.width / cell.block as usize,
        "FP4 native reference extent"
    );
    ensure!(
        c[..reference.codes.bytes.len()] == reference.codes.bytes
            && s[..reference.scales.bytes.len()] == reference.scales.bytes,
        "FP4 native-byte DEFECT block={} rows={} width={} graph={} group={}",
        cell.block,
        cell.rows,
        cell.width,
        graph,
        group
    );
    ensure!(
        c[reference.codes.bytes.len()..]
            .iter()
            .chain(&s[reference.scales.bytes.len()..])
            .all(|&b| b == 0xa5),
        "FP4 output guard DEFECT"
    );
    if group == 2 {
        stream.memcpy_htod(
            &[0, 1, 1, 2 * capacity as i32 + 4, 1, 0, 0, 0],
            &mut metadata,
        )?;
        stream.memcpy_htod(&vec![0xa5u8; code_count + 16], &mut codes)?;
        stream.memcpy_htod(&vec![0xa5u8; scale_count + 16], &mut scales)?;
        execute()?;
        ensure!(
            stream
                .clone_dtoh(&codes)?
                .iter()
                .chain(&stream.clone_dtoh(&scales)?)
                .all(|&b| b == 0xa5),
            "FP4 incomplete-group publication DEFECT"
        );
    }
    let control =
        !graph && group == 1 && cell.rows == 1 && cell.width == 512 && cell.pattern == "pattern";
    if control {
        let block = cell.block as usize;
        for lane in 0..block {
            host.swap(pad / 2 + lane, pad / 2 + lane + block);
        }
        stream.memcpy_htod(&host, &mut input)?;
        execute()?;
        let c = stream.clone_dtoh(&codes)?;
        let s = stream.clone_dtoh(&scales)?;
        ensure!(
            c[pad..pad + reference.codes.bytes.len()] != reference.codes.bytes
                || s[pad..pad + reference.scales.bytes.len()] != reference.scales.bytes,
            "FP4 wrong-group control escaped"
        );
    }
    Ok(control)
}

#[test]
#[ignore = "requires GPU lease and D1_F1_CODEC_REFERENCE native publisher fixture"]
fn fp4_pack_gpu() -> Result<()> {
    let path = std::env::var("D1_F1_CODEC_REFERENCE").context("D1_F1_CODEC_REFERENCE required")?;
    let fixture: Fixture = serde_json::from_slice(&std::fs::read(path)?)?;
    ensure!(
        fixture.reference_only && fixture.cases.len() == 40,
        "FP4 reference matrix requires 40 publisher cells"
    );
    let ctx = crate::backend::gpu::cubin::test_context(0)?;
    let mut cases = 0;
    let mut controls = 0;
    for cell in &fixture.cases {
        for graph in [false, true] {
            for group in [1, 2] {
                controls += usize::from(gate_cell(&ctx, cell, graph, group, Dtype::BF16)?);
                cases += 1;
            }
        }
    }
    ensure!(controls == 2, "FP4 control coverage");
    println!(
        "PASS FP4_PACK cases={cases} native_bits=0 guards=true graph_replay=true incomplete_group=true wrong_group_controls={controls}"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn physical_cell(width: usize, block: u32, storage: Dtype) -> Cell {
    let rows = 3;
    let vector = if width == 4096 { 128 } else { width };
    let rotating = vector >= 64;
    let mut input = Vec::new();
    let mut codes = Vec::new();
    let mut scales = Vec::new();
    for i in (0..width * rows).step_by(2) {
        let shift = (i / block as usize) % 3;
        let magnitude = (1 << shift) as f32;
        if i % block as usize == 0 {
            scales.push(if block == 16 {
                0x23 + 8 * shift as u8
            } else {
                0x7d + shift as u8
            });
        }
        let rotate = rotating && i % vector >= vector - 64;
        let (x, y) = match (i / 2) % 7 {
            0 if !rotate => (0.0, -0.0),
            1 | 4 => (-magnitude, magnitude),
            2 => (-magnitude, -magnitude),
            5 => (magnitude, magnitude),
            _ => (magnitude, -magnitude),
        };
        for value in [x, y] {
            let word = if storage == Dtype::F16 {
                half::f16::from_f32(value).to_bits()
            } else {
                bf16::from_f32(value).to_bits()
            };
            input.extend(word.to_le_bytes());
        }
        let (low, high) = if rotate { (-y, x) } else { (x, y) };
        let nibble = |v: f32| {
            let mag = if v == 0.0 {
                0
            } else if block == 16 {
                7
            } else {
                6
            };
            mag | (u8::from(v.is_sign_negative()) << 3)
        };
        codes.push(nibble(low) | (nibble(high) << 4));
    }
    Cell {
        rows,
        width,
        block,
        pattern: if rotating {
            "physical-rotary"
        } else {
            "physical"
        }
        .into(),
        input: Bytes { bytes: input },
        runs: vec![Native {
            codes: Bytes { bytes: codes },
            scales: Bytes { bytes: scales },
        }],
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "CUDA FP4 physical input, RoPE and isolated nonfinite gates"]
fn fp4_pack_physical_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let ctx = crate::backend::gpu::cubin::test_context(0)?;
    let fp16 = cubin::capability(&ctx)? == 75;
    let storage = if fp16 { Dtype::F16 } else { Dtype::BF16 };
    if let Ok(id) = std::env::var("FF_DSA_GUARD_CHILD") {
        let (block, bad) = id.split_once('-').context("FP4 child case")?;
        let mut cell = physical_cell(32, block.parse()?, storage);
        cell.pattern = "trap".into();
        let word = match (fp16, bad) {
            (true, "nan") => 0x7e00u16,
            (true, "inf") => 0x7c00,
            (false, "nan") => 0x7fc0,
            (false, "inf") => 0x7f80,
            _ => anyhow::bail!("unexpected FP4 trap case {id}"),
        };
        let lane = if bad == "nan" { 17 } else { 6 };
        cell.input.bytes[2 * lane..2 * lane + 2].copy_from_slice(&word.to_le_bytes());
        gate_cell(&ctx, &cell, false, 1, storage)?;
        anyhow::bail!("FP4 trap child returned");
    }
    for block in [16, 32] {
        for width in [32, 96, 4096] {
            let cell = physical_cell(width, block, storage);
            for graph in [false, true] {
                for group in [1, 2] {
                    gate_cell(&ctx, &cell, graph, group, storage)?;
                }
            }
        }
        let test_name = concat!(module_path!(), "::fp4_pack_physical_gpu")
            .split_once("::")
            .expect("test crate module")
            .1;
        for bad in ["nan", "inf"] {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args([
                    test_name,
                    "--exact",
                    "--include-ignored",
                    "--test-threads=1",
                    "--nocapture",
                ])
                .env("FF_DSA_GUARD_CHILD", format!("{block}-{bad}"))
                .output()?;
            ensure!(
                output.status.success()
                    && String::from_utf8_lossy(&output.stdout).contains("FP4_NONFINITE_REJECTED"),
                "FP4 {block}-{bad} child {:?}: {} {}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }
    println!(
        "PASS FP4_PHYSICAL storage={storage:?} finite=24 controls=4 guard_and_native_bytes=exact"
    );
    Ok(())
}

#[derive(serde::Deserialize)]
struct LookupCell {
    rows: usize,
    records: Vec<u8>,
    decoded: Vec<u8>,
    codes: Vec<u8>,
    scales: Vec<u8>,
}
#[derive(serde::Deserialize)]
struct LookupFixture {
    reference_only: bool,
    cells: Vec<LookupCell>,
}

fn lookup_cell(ctx: &Arc<CudaContext>, c: &LookupCell, graph: bool, offset: usize) -> Result<bool> {
    ensure!(
        c.records.len() == c.rows * 6336
            && c.decoded.len() == c.rows * 12288
            && c.codes.len() == c.rows * 6144
            && c.scales.len() == c.rows * 192,
        "lookup fixture extent"
    );
    let stream = ctx.new_stream()?;
    let capacity = c.rows + 1;
    let mut host = vec![0x7f; offset];
    host.extend_from_slice(&c.records);
    host.resize(offset + capacity * 6336, 0x7f);
    let mut records = stream.clone_htod(&host)?;
    let mut codes = stream.clone_htod(&vec![0xa5u8; offset + capacity * 6144 + 16])?;
    let mut scales = stream.clone_htod(&vec![0xa5u8; offset + capacity * 192 + 16])?;
    let decoded = stream.clone_htod(&vec![bf16::from_bits(0x42f6); capacity * 6144 + 8])?;
    let mut metadata =
        stream.clone_htod(&[0, c.rows as i32, c.rows as i32, capacity as i32, 1, 0, 0, 0])?;
    let sequence = metadata.device_ptr(&stream).0;
    let views = Fp8LookupViews {
        records: view(
            &records,
            &stream,
            offset,
            [capacity as u32, 24, 264],
            [6336, 264, 1],
        )?,
        codes: view(&codes, &stream, offset, [capacity as u32, 6144], [6144, 1])?,
        scales: view(&scales, &stream, offset, [capacity as u32, 192], [192, 1])?,
        sequence: SeqRef { ptr: sequence },
    };
    let plan = if offset == 0 {
        let plan = Fp8LookupPlan::new(ctx, views)?;
        #[cfg(feature = "cuda")]
        {
            let arch = DeviceArchitecture::Cuda(cubin::capability(ctx)?);
            let want_threads = if fp8_lookup_vector_eligible(&arch) {
                32
            } else {
                256
            };
            assert_eq!(plan.grid.block_dim.0, want_threads);
        }
        plan
    } else {
        let plan = Fp8LookupPlan::bind(ctx, views, true)?;
        assert_eq!(plan.grid.block_dim.0, if offset == 32 { 32 } else { 256 });
        plan
    };
    let decode = cubin::module(ctx, "quantize")?.load_function("fp8_lookup_decode")?;
    let decode_ptr = decoded.device_ptr(&stream).0;
    unsafe {
        stream
            .launch_builder(&decode)
            .arg(&views.records.ptr)
            .arg(&decode_ptr)
            .arg(&sequence)
            .arg(&plan.shape[0])
            .arg(&plan.shape[1])
            .arg(&plan.shape[2])
            .launch(crate::backend::gpu::ops::common::flat(capacity * 6144))?;
    }
    let got = stream.clone_dtoh(&decoded)?;
    for (value, pair) in got.iter().zip(c.decoded.as_chunks::<2>().0) {
        ensure!(
            value.to_bits() == u16::from_le_bytes(*pair),
            "native lookup decode-bit DEFECT"
        );
    }
    ensure!(
        got[c.rows * 6144..].iter().all(|v| v.to_bits() == 0x42f6),
        "lookup decode guard DEFECT"
    );
    let captured = if graph {
        Some(crate::backend::gpu::testing::capture(&stream, || {
            plan.run(&stream)?;
            Ok(())
        })?)
    } else {
        None
    };
    let execute = || -> Result<()> {
        if let Some(g) = &captured {
            g.launch()?;
        } else {
            plan.run(&stream)?;
        }
        Ok(())
    };
    for live in [c.rows, 1] {
        stream.memcpy_htod(
            &[0, live as i32, live as i32, capacity as i32, 1, 0, 0, 0],
            &mut metadata,
        )?;
        stream.memcpy_htod(&vec![0xa5u8; offset + capacity * 6144 + 16], &mut codes)?;
        stream.memcpy_htod(&vec![0xa5u8; offset + capacity * 192 + 16], &mut scales)?;
        execute()?;
        let got = stream.clone_dtoh(&codes)?;
        let scale = stream.clone_dtoh(&scales)?;
        ensure!(
            got[offset..offset + live * 6144] == c.codes[..live * 6144]
                && scale[offset..offset + live * 192] == c.scales[..live * 192],
            "native lookup prepared-bit DEFECT"
        );
        ensure!(
            got[..offset]
                .iter()
                .chain(&got[offset + live * 6144..])
                .chain(&scale[..offset])
                .chain(&scale[offset + live * 192..])
                .all(|&b| b == 0xa5),
            "native lookup active-row guard DEFECT"
        );
    }
    let control = c.rows == 1 && !graph;
    if control {
        host.swap(offset + 256 + 6, offset + 256 + 7);
        stream.memcpy_htod(&host, &mut records)?;
        execute()?;
        let scale = stream.clone_dtoh(&scales)?;
        let mut expected = c.scales.clone();
        expected.swap(6, 7);
        ensure!(
            expected != c.scales && scale[offset..offset + 192] == expected,
            "native lookup swapped-scale control escaped"
        );
    }
    Ok(control)
}

#[test]
#[ignore = "requires GPU lease and D1_F1_LOOKUP_REFERENCE model-definition fixture"]
fn fp8_lookup_prepare_gpu() -> Result<()> {
    let path =
        std::env::var("D1_F1_LOOKUP_REFERENCE").context("D1_F1_LOOKUP_REFERENCE required")?;
    let fixture: LookupFixture = serde_json::from_slice(&std::fs::read(path)?)?;
    ensure!(
        fixture.reference_only && fixture.cells.len() == 8,
        "lookup reference matrix"
    );
    let ctx = crate::backend::gpu::cubin::test_context(0)?;
    let mut controls = 0;
    for c in &fixture.cells {
        for graph in [false, true] {
            for offset in [0, 16, 32] {
                controls += usize::from(lookup_cell(&ctx, c, graph, offset)?);
            }
        }
    }
    let s = ctx.new_stream()?;
    let cell = &fixture.cells[0];
    for width in [32u32, 224] {
        let k = width as usize;
        let mut record = cell.records[..k].to_vec();
        record.extend_from_slice(&cell.records[256..256 + k / 32]);
        let records = s.clone_htod(&record)?;
        let codes = s.alloc_zeros::<u8>(k)?;
        let scales = s.alloc_zeros::<u8>(k / 32)?;
        let meta = s.clone_htod(&[0i32, 1, 1, 1, 1, 0, 0, 0])?;
        let bytes = record.len() as u32;
        let views = Fp8LookupViews {
            records: view(
                &records,
                &s,
                0,
                [1, 1, bytes],
                [u64::from(bytes), u64::from(bytes), 1],
            )?,
            codes: view(&codes, &s, 0, [1, width], [u64::from(width), 1])?,
            scales: view(&scales, &s, 0, [1, width / 32], [u64::from(width / 32), 1])?,
            sequence: SeqRef {
                ptr: meta.device_ptr(&s).0,
            },
        };
        let plan = Fp8LookupPlan::bind(&ctx, views, true)?;
        assert_eq!(plan.grid.block_dim.0, 256);
        plan.run(&s)?;
        ensure!(
            s.clone_dtoh(&codes)? == cell.codes[..k]
                && s.clone_dtoh(&scales)? == cell.scales[..k / 32],
            "generic lookup width {width} disagrees with reference"
        );
    }
    ensure!(controls == 6, "lookup control coverage");
    println!(
        "PASS FP8_LOOKUP_PREPARE cases=48 generic_widths=2 decode_bits=0 prepared_bits=0 live_graph_replay=true guards=true swapped_scale_controls={controls}"
    );
    Ok(())
}

fn projection_residual(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    cell: &LookupCell,
    projection: &Fp8LookupProjection,
    projected: &crate::backend::gpu::CudaSlice<bf16>,
    records: &mut crate::backend::gpu::CudaSlice<u8>,
    sequence: SeqRef,
) -> Result<()> {
    use crate::backend::gpu::ops::gated_residual::GatedResidualPlan;
    use crate::backend::gpu::ops::gated_residual::GatedResidualViews;
    const WIDTH: usize = 5120;
    // 2026-10-28 score-gate-freeze-r1, unchanged from the isolated residual gate.
    const GATE_LIMIT: f64 = 5.408762987491045e-7;
    let count = cell.rows * 4 * WIDTH;
    let x: Vec<_> = (0..count)
        .map(|i| bf16::from_f32(((i * 37 + 11) % 251) as f32 / 64.0 - 1.953125))
        .collect();
    let qw: Vec<_> = (0..4 * WIDTH)
        .map(|i| bf16::from_f32(0.5 + ((i * 17 + 3) % 31) as f32 / 32.0))
        .collect();
    let kw: Vec<_> = (0..4 * WIDTH)
        .map(|i| bf16::from_f32(0.5 + ((i * 29 + 7) % 47) as f32 / 64.0))
        .collect();
    let mask: Vec<_> = (0..cell.rows).map(|r| u8::from(r % 3 != 1)).collect();
    let input = stream.clone_htod(&x)?;
    let q_weight = stream.clone_htod(&qw)?;
    let k_weight = stream.clone_htod(&kw)?;
    let device_mask = stream.clone_htod(&mask)?;
    let sentinel = bf16::from_bits(0x42f7);
    let out = stream.clone_htod(&vec![sentinel; count + 16])?;
    let gates = stream.clone_htod(&vec![127.0f32; cell.rows * 4 + 16])?;
    let stream_shape = [cell.rows as u32, 4, WIDTH as u32];
    let stream_stride = [(4 * WIDTH) as u64, WIDTH as u64, 1];
    let residual = GatedResidualPlan::new(
        ctx,
        GatedResidualViews {
            input: view(&input, stream, 0, stream_shape, stream_stride)?,
            projection: view(projected, stream, 0, [cell.rows as u32, 25600], [25600, 1])?,
            q_weight: view(&q_weight, stream, 0, [4, WIDTH as u32], [WIDTH as u64, 1])?,
            k_weight: view(&k_weight, stream, 0, [4, WIDTH as u32], [WIDTH as u64, 1])?,
            mask: view(&device_mask, stream, 0, [cell.rows as u32], [1])?,
            output: view(&out, stream, 0, stream_shape, stream_stride)?,
            gates: view(&gates, stream, 0, [cell.rows as u32, 4], [4, 1])?,
            sequence,
        },
        1e-20,
        1e-6,
    )?;
    projection.run(stream)?;
    residual.run(stream)?;
    let normal = stream.clone_dtoh(&out)?;
    let normal_gates = stream.clone_dtoh(&gates)?;
    let kv = stream.clone_dtoh(projected)?;
    crate::backend::gpu::testing::capture(stream, || {
        projection.run(stream)?;
        residual.run(stream)?;
        Ok(())
    })?
    .launch()?;
    ensure!(
        stream.clone_dtoh(&out)? == normal && stream.clone_dtoh(&gates)? == normal_gates,
        "lookup residual composed graph/eager bits DEFECT"
    );
    ensure!(
        normal[count..].iter().all(|&v| v == sentinel)
            && normal_gates[cell.rows * 4..].iter().all(|&v| v == 127.0),
        "lookup residual composed guards DEFECT"
    );
    let mut oracle = vec![0.0f64; count];
    let mut output_bounds = vec![0.0f64; count];
    let mut gate_error = 0.0f64;
    let mut output_error = 0.0f64;
    for row in 0..cell.rows {
        for copy in 0..4 {
            let base = (row * 4 + copy) * WIDTH;
            let key = row * 25600 + copy * WIDTH;
            let mut h2 = 0.0f64;
            let mut k2 = 0.0f64;
            let mut dot = 0.0f64;
            for d in 0..WIDTH {
                let h = f64::from(x[base + d].to_f32());
                let k = f64::from(kv[key + d].to_f32());
                h2 += h * h;
                k2 += k * k;
                dot += h
                    * k
                    * f64::from(qw[copy * WIDTH + d].to_f32())
                    * f64::from(kw[copy * WIDTH + d].to_f32());
            }
            let normalized = dot
                / ((h2 / WIDTH as f64 + 1e-20) * (k2 / WIDTH as f64 + 1e-20)).sqrt()
                / (WIDTH as f64).sqrt();
            let signed_root = normalized.abs().max(1e-6).sqrt().copysign(normalized);
            let expected_gate = if mask[row] == 0 {
                0.0
            } else {
                1.0 / (1.0 + (-signed_root).exp())
            };
            gate_error =
                gate_error.max((f64::from(normal_gates[row * 4 + copy]) - expected_gate).abs());
            for d in 0..WIDTH {
                let index = base + d;
                let h = f64::from(x[index].to_f32());
                let value = f64::from(kv[row * 25600 + 4 * WIDTH + d].to_f32());
                oracle[index] = h + expected_gate * value;
                // Frozen gate error, two FP32 operations and the final BF16 rounding.
                output_bounds[index] = GATE_LIMIT * value.abs()
                    + oracle[index].abs() / 256.0
                    + 3.0 * f64::from(f32::EPSILON) * (h.abs() + value.abs())
                    + 1e-30;
                ensure!(
                    (f64::from(normal[index].to_f32()) - oracle[index]).abs()
                        <= output_bounds[index],
                    "lookup residual propagated error DEFECT at {index}"
                );
                output_error =
                    output_error.max((f64::from(normal[index].to_f32()) - oracle[index]).abs());
                ensure!(
                    normal[index].is_finite() && (mask[row] != 0 || normal[index] == x[index]),
                    "lookup residual mask/finite DEFECT"
                );
            }
        }
    }
    ensure!(
        gate_error <= GATE_LIMIT,
        "lookup residual composed DEFECT gate_error={gate_error} output_error={output_error}"
    );
    let mut reordered = cell.records.clone();
    for row in reordered.as_chunks_mut::<{ 24 * 264 }>().0 {
        row.rotate_left(13 * 264);
    }
    stream.memcpy_htod(&reordered, records)?;
    projection.run(stream)?;
    residual.run(stream)?;
    let wrong = stream.clone_dtoh(&out)?;
    ensure!(
        wrong[..count]
            .iter()
            .zip(&oracle)
            .zip(&output_bounds)
            .any(|((a, b), bound)| (f64::from(a.to_f32()) - b).abs() > *bound),
        "lookup residual wrong-native-row control escaped"
    );
    stream.memcpy_htod(&cell.records, records)?;
    projection.run(stream)?;
    println!(
        "LOOKUP_RESIDUAL rows={} fp64_from_projected_boundary=true gate_max={gate_error} output_max={output_error} graph_bits=0 masks_exact=true wrong_native_row_control=true",
        cell.rows
    );
    Ok(())
}

fn projection_cell(ctx: &Arc<CudaContext>, cell: &LookupCell) -> Result<()> {
    const K: usize = 6144;
    const N: usize = 25600;
    let stream = ctx.new_stream()?;
    let table = [0x38u8, 0xb8, 0x30, 0xb0, 0x40, 0xc0, 0];
    let weight: Vec<_> = (0..N * K)
        .map(|i| table[((i / K * 17 + i % K * 29) % 251) % 7])
        .collect();
    let scales: Vec<_> = (0..N / 32 * (K / 32))
        .map(|i| (123 + (i / (K / 32) * 7 + i % (K / 32) * 11) % 5) as u8)
        .collect();
    let w = stream.clone_htod(&weight)?;
    let mut ws = stream.clone_htod(&scales)?;
    let mut records = stream.clone_htod(&cell.records)?;
    let codes = stream.alloc_zeros::<u8>(cell.rows * K)?;
    let prepared_scales = stream.alloc_zeros::<u8>(cell.rows * K / 32)?;
    let sentinel = bf16::from_bits(0x42f7);
    let output = stream.clone_htod(&vec![sentinel; cell.rows * N + 16])?;
    let sequence = stream.clone_htod(&[
        0,
        cell.rows as i32,
        cell.rows as i32,
        cell.rows as i32,
        1,
        0,
        0,
        0,
    ])?;
    let ptr = sequence.device_ptr(&stream).0;
    let lookup = Fp8LookupViews {
        records: view(
            &records,
            &stream,
            0,
            [cell.rows as u32, 24, 264],
            [6336, 264, 1],
        )?,
        codes: view(
            &codes,
            &stream,
            0,
            [cell.rows as u32, K as u32],
            [K as u64, 1],
        )?,
        scales: view(
            &prepared_scales,
            &stream,
            0,
            [cell.rows as u32, K as u32 / 32],
            [(K / 32) as u64, 1],
        )?,
        sequence: SeqRef { ptr },
    };
    let plan = Fp8LookupProjection::new(
        ctx,
        lookup,
        view(&w, &stream, 0, [N as u32, K as u32], [K as u64, 1])?,
        view(
            &ws,
            &stream,
            0,
            [N as u32 / 32, K as u32 / 32],
            [(K / 32) as u64, 1],
        )?,
        view(
            &output,
            &stream,
            0,
            [cell.rows as u32, N as u32],
            [N as u64, 1],
        )?,
    )?;
    plan.run(&stream)?;
    let eager = stream.clone_dtoh(&output)?;
    ensure!(
        stream.clone_dtoh(&codes)? == cell.codes
            && stream.clone_dtoh(&prepared_scales)? == cell.scales,
        "lookup projection preparation DEFECT"
    );
    crate::backend::gpu::testing::capture(&stream, || {
        plan.run(&stream)?;
        Ok(())
    })?
    .launch()?;
    ensure!(
        stream.clone_dtoh(&output)? == eager,
        "lookup projection graph/eager bits DEFECT"
    );
    ensure!(
        eager[..cell.rows * N].iter().all(|v| v.is_finite())
            && eager[cell.rows * N..].iter().all(|&v| v == sentinel),
        "lookup projection finite/guard DEFECT"
    );
    let mut oracle = Vec::new();
    for row in 0..cell.rows {
        for column in [0, 31, 32, 5119, 5120, 8191, 8192, 20479, 20480, 25599] {
            let mut sum = 0.0f64;
            let mut absolute = 0.0f64;
            for inner in 0..K {
                let a = f64::from(crate::numerics::fp8::decode_e4m3(
                    cell.codes[row * K + inner],
                )) * 2.0f64.powi(i32::from(cell.scales[row * (K / 32) + inner / 32]) - 127);
                let b = f64::from(crate::numerics::fp8::decode_e4m3(
                    weight[column * K + inner],
                )) * 2.0f64
                    .powi(i32::from(scales[column / 32 * (K / 32) + inner / 32]) - 127);
                let product = a * b;
                sum += product;
                absolute += product.abs();
            }
            // Shared native-linear bound: FP32 gamma_(K+2G), BF16 output rounding, FP64 roundoff.
            let terms = (K + 2 * (K / 32)) as f64 * f64::from(f32::EPSILON);
            let bound = terms / (1.0 - terms) * absolute + sum.abs() / 256.0 + 1e-30;
            let index = row * N + column;
            ensure!(
                (f64::from(eager[index].to_f32()) - sum).abs() <= bound,
                "lookup native projection DEFECT rows={} row={row} column={column} actual={} reference={sum} bound={bound}",
                cell.rows,
                eager[index]
            );
            oracle.push((index, sum, bound));
        }
    }
    projection_residual(
        ctx,
        &stream,
        cell,
        &plan,
        &output,
        &mut records,
        lookup.sequence,
    )?;
    let wrong: Vec<_> = scales.iter().map(|&v| v + 1).collect();
    stream.memcpy_htod(&wrong, &mut ws)?;
    plan.run(&stream)?;
    let mutant = stream.clone_dtoh(&output)?;
    ensure!(
        oracle.iter().any(
            |&(i, reference, bound)| (f64::from(mutant[i].to_f32()) - reference).abs() > bound
        ),
        "lookup projection scale control escaped"
    );
    println!(
        "LOOKUP_PROJECTION rows={} weight_codes=[25600,6144] scales=[800,192] fp64_samples={} graph_bits=0 scale_control=true",
        cell.rows,
        oracle.len()
    );
    Ok(())
}

#[test]
#[ignore = "requires GPU lease and D1_F1_LOOKUP_REFERENCE; production-shape native projection"]
fn fp8_lookup_projection_gpu() -> Result<()> {
    let path =
        std::env::var("D1_F1_LOOKUP_REFERENCE").context("D1_F1_LOOKUP_REFERENCE required")?;
    let fixture: LookupFixture = serde_json::from_slice(&std::fs::read(path)?)?;
    ensure!(
        fixture.reference_only && fixture.cells.len() == 8,
        "lookup projection reference matrix"
    );
    let ctx = crate::backend::gpu::cubin::test_context(0)?;
    let mut cells = 0;
    for row in [1, 17] {
        let cell = fixture
            .cells
            .iter()
            .find(|c| c.rows == row)
            .context("lookup production row cell missing")?;
        projection_cell(&ctx, cell)?;
        cells += 1;
    }
    println!(
        "PASS FP8_LOOKUP_PROJECTION cases={cells} weight_bytes=157440000 fp64_sampled=true all_outputs_finite=true graph_bits=0 guards=true wrong_scale_controls=2 composed_residual_cells=2 wrong_native_row_controls=2"
    );
    Ok(())
}
#[test]
fn synthetic_arch_selectors_match_parent_matrix() {
    use crate::backend::gpu::ops::attention::index_score::score_symbol;
    use crate::backend::gpu::ops::attention::index_score::tensor_selected;
    use crate::backend::gpu::ops::gated_residual::gated_residual_symbol;
    use crate::backend::gpu::ops::moe::combine::combine_prefill_half_symbol;
    use crate::backend::gpu::ops::moe::decode::decode_checked_half;
    use crate::backend::gpu::ops::moe::decode::decode_skinny_shared_eligible;
    use crate::backend::gpu::ops::moe::decode::native_fp8_quant_symbol;
    use crate::backend::gpu::ops::moe::decode::native_moe_bf16_supported;
    use crate::backend::gpu::ops::moe::prefill::prefill_fp16_eligible;
    use crate::backend::gpu::ops::moe::prefill::prefill_row_tiled_eligible;
    use crate::backend::gpu::ops::moe::prefill::prefill_silu_symbol;
    use crate::model_spec::ExpertFormat::{Bf16, Bf16Separate, Fp8W8a16};
    let (sm75, sm80, sm89, sm120, sm121, hip) = (
        DeviceArchitecture::Cuda(75),
        DeviceArchitecture::Cuda(80),
        DeviceArchitecture::Cuda(89),
        DeviceArchitecture::Cuda(120),
        DeviceArchitecture::Cuda(121),
        DeviceArchitecture::Hip("gfx1100".into()),
    );
    assert!(decode_checked_half(&sm75) && !decode_checked_half(&sm80));
    assert!(
        !decode_skinny_shared_eligible(&sm75)
            && decode_skinny_shared_eligible(&sm80)
            && decode_skinny_shared_eligible(&sm89)
            && decode_skinny_shared_eligible(&hip)
    );
    assert!(!native_moe_bf16_supported(&sm75) && native_moe_bf16_supported(&sm80));
    assert_eq!(native_fp8_quant_symbol(&sm75), "fp8_quant_f32_128_fp16");
    assert_eq!(native_fp8_quant_symbol(&sm80), "fp8_quant_f32_128");
    assert_eq!(
        combine_prefill_half_symbol(&sm75),
        Some("moe_combine_prefill_fp16")
    );
    assert_eq!(combine_prefill_half_symbol(&sm80), None);
    assert!(
        fp8_lookup_vector_eligible(&sm75)
            && fp8_lookup_vector_eligible(&sm121)
            && !fp8_lookup_vector_eligible(&sm89)
            && fp8_lookup_vector_eligible(&hip)
    );
    assert!(!fp4_pack_default_bf16_supported(&sm75) && fp4_pack_default_bf16_supported(&sm80));
    assert!(prefill_fp16_eligible(&sm75, Fp8W8a16) && !prefill_fp16_eligible(&sm80, Fp8W8a16));
    assert_eq!(prefill_silu_symbol(&sm75, Bf16), "silu_mul_bf16");
    assert_eq!(prefill_silu_symbol(&sm75, Bf16Separate), "silu_mul_bf16");
    assert_eq!(prefill_silu_symbol(&sm75, Fp8W8a16), "silu_mul");
    assert_eq!(prefill_silu_symbol(&sm80, Bf16), "silu_mul");
    assert_eq!(prefill_silu_symbol(&sm89, Bf16), "silu_mul");
    assert_eq!(prefill_silu_symbol(&hip, Bf16), "silu_mul");
    for arch in [&sm75, &sm80, &sm89, &sm120, &sm121] {
        assert!(
            prefill_row_tiled_eligible(arch, Bf16)
                && prefill_row_tiled_eligible(arch, Bf16Separate)
                && !prefill_row_tiled_eligible(arch, Fp8W8a16)
        );
    }
    assert!(
        prefill_row_tiled_eligible(&hip, Bf16)
            && prefill_row_tiled_eligible(&hip, Bf16Separate)
            && prefill_row_tiled_eligible(&hip, Fp8W8a16)
    );
    assert_eq!(
        gated_residual_symbol(&sm75, Dtype::F16).ok(),
        Some("normalized_gate_residual_fp16")
    );
    assert!(gated_residual_symbol(&sm80, Dtype::F16).is_err());
    assert_eq!(
        fp4_pack_symbol(&sm75, Dtype::F16, 16).ok(),
        Some("fp4_pack_e4m3_16_f16")
    );
    assert!(fp4_pack_symbol(&sm80, Dtype::F16, 16).is_err());
    assert!(tensor_selected(&sm75, 40, 160) && !tensor_selected(&sm75, 40, 159));
    assert!(
        tensor_selected(&sm121, 40, 160)
            && tensor_selected(&sm120, 40, 160)
            && !tensor_selected(&sm120, 40, 159)
    );
    assert_eq!(
        score_symbol(&sm75, true, false),
        "index_score_fp4_128_tensor_fp16"
    );
    assert_eq!(
        score_symbol(&sm120, true, true),
        "index_score_fp4_128_candidates_tensor_bf16"
    );
    assert_eq!(
        score_symbol(&sm121, true, true),
        "index_score_fp4_128_candidates_tensor_bf16"
    );
}
