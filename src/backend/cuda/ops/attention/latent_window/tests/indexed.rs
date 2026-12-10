use super::super::*;
use crate::backend::cuda::engine::contracts::SeqRef;
use crate::backend::cuda::engine::contracts::view;
use crate::backend::gpu::DevicePtr;
use anyhow::Context;

#[test]
#[ignore = "requires a GPU window acknowledged by FF_DS41_GPU_WINDOW"]
fn indexed_plans_share_the_context_function_gpu() -> Result<()> {
    ensure!(std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"));
    #[cfg(feature = "cuda")]
    let contexts = {
        let primary = crate::backend::cuda::engine::cubin::test_context(0)?;
        let device = cudarc::driver::result::device::get(0)?;
        let mut raw = std::ptr::null_mut();
        let secondary = unsafe {
            cudarc::driver::sys::cuCtxCreate_v4(&mut raw, std::ptr::null_mut(), 0, device)
                .result()?;
            match CudaContext::from_raw_context(0, device, raw) {
                Ok(context) => context,
                Err(error) => {
                    if cudarc::driver::result::ctx::get_current()? == Some(raw) {
                        cudarc::driver::sys::cuCtxDestroy_v2(raw).result()?;
                    }
                    return Err(error.into());
                }
            }
        };
        crate::backend::cuda::engine::cubin::record_device(&secondary)?;
        [primary, secondary]
    };
    #[cfg(feature = "rocm")]
    let contexts = [crate::backend::cuda::engine::cubin::test_context(0)?];
    for ctx in contexts {
        let s = ctx.new_stream()?;
        let ops = LatentWindowAttention::new(&ctx)?;
        let q = s.alloc_zeros::<bf16>(512)?;
        let mut raw = vec![0x38u8; 128 * 512];
        raw[512..1024].fill(0x40);
        let raw = s.clone_htod(&raw)?;
        let scales = s.clone_htod(&[127u8; 128 * 16])?;
        let slots = s.alloc_zeros::<i32>(128)?;
        let sink = s.alloc_zeros::<f32>(1)?;
        let inverse = s.clone_htod(&[1.0f32, 0.0])?;
        let packed = s.alloc_zeros::<u8>(256)?;
        let packed_scales = s.alloc_zeros::<u8>(32)?;
        let selected = s.clone_htod(&[-1i32; 1024])?;
        let count = s.clone_htod(&[1u32])?;
        let meta = s.clone_htod(&[0i32, 2, 2, 128, 1, 0, 0, 0])?;
        let output = s.clone_htod(&[bf16::NEG_ONE; 2 * 512 + 1])?;
        let inputs = IndexedInputs {
            window: LwaInputs {
                q: view(&q, &s, 0, [1, 512], [512, 1])?,
                k_codes: view(&raw, &s, 0, [128, 512], [512, 1])?,
                k_scales: view(&scales, &s, 0, [128, 16], [16, 1])?,
                slot_ids: view(&slots, &s, 0, [128], [1])?,
                sink: view(&sink, &s, 0, [1], [1])?,
                inv_rotary: view(&inverse, &s, 0, [2], [1])?,
            },
            packed: view(&packed, &s, 0, [1, 256], [256, 1])?,
            scales: view(&packed_scales, &s, 0, [1, 32], [32, 1])?,
            selected: view(&selected, &s, 0, [2, 512], [512, 1])?,
            committed: view(&count, &s, 0, [1], [1])?,
            sequence: SeqRef {
                ptr: meta.device_ptr(&s).0,
            },
            ratio: 2,
        };
        let out = view(&output, &s, 0, [1, 512], [512, 1])?;
        for overlapping in [false, true] {
            let ptr = out.ptr + out.span_bytes - if overlapping { 16 } else { 0 };
            let mut altered = inputs;
            altered.window.sink = unsafe { Tensor::new(ptr, [1], [1], 4)? };
            assert_eq!(
                IndexedAttentionPlan::new(&ops.indexed, altered, out, 0).is_err(),
                overlapping
            );
            altered = inputs;
            altered.window.inv_rotary = unsafe { Tensor::new(ptr, [8], [1], 32)? };
            assert_eq!(
                IndexedAttentionPlan::new(&ops.indexed, altered, out, 0).is_err(),
                overlapping
            );
        }
        let storage = s.alloc_zeros::<u8>(528)?;
        for (offset, overlap) in [(496, true), (512, false)] {
            let mut codes = TensorMut(view(&storage, &s, 0, [1, 512], [512, 1])?);
            let mut scales = TensorMut(view(&storage, &s, offset, [1, 16], [16, 1])?);
            assert_eq!(
                ops.act_quant(&s, inputs.window.q, &mut codes, &mut scales)
                    .is_err(),
                overlap
            );
        }
        for row in [1usize, 0, 1] {
            let plan = IndexedAttentionPlan::new(
                &ops.indexed,
                inputs,
                view(&output, &s, row * 512, [1, 512], [512, 1])?,
                row as u32,
            )?;
            #[cfg(feature = "cuda")]
            assert_eq!(plan.kernel.cu_function(), ops.indexed.cu_function());
            plan.run(&s)?;
        }
        let result = s.clone_dtoh(&output)?;
        ensure!(result[..512].iter().all(|&v| v == bf16::from_f32(0.5)));
        ensure!(result[512..1024].iter().all(|&v| v == bf16::ONE));
        ensure!(result[1024] == bf16::NEG_ONE);
    }
    Ok(())
}

#[derive(serde::Deserialize)]
struct Cell {
    layer: usize,
    position: usize,
    ratio: u32,
    capacity: u32,
    query: Vec<u16>,
    raw_codes: Vec<u8>,
    raw_scales: Vec<u8>,
    compressed_codes: Vec<u8>,
    compressed_scales: Vec<u8>,
    selected: Vec<i32>,
    sink: Vec<f32>,
    output: Vec<u16>,
    spread: f64,
    bound: f64,
    reference_stores: String,
}
#[derive(serde::Deserialize)]
struct Fixture {
    reference_only: bool,
    candidate_seen: bool,
    cells: Vec<Cell>,
}

struct Outcome {
    raw: usize,
    exempt: usize,
    defects: usize,
    maximum: f64,
    score_control: bool,
}

fn cell(
    ctx: &Arc<CudaContext>,
    indexed: &CudaFunction,
    record: &Cell,
    graph: bool,
    control: bool,
    publisher: &[f32],
) -> Result<Outcome> {
    let s = ctx.new_stream()?;
    let q = s.clone_htod(
        &record
            .query
            .iter()
            .copied()
            .map(bf16::from_bits)
            .collect::<Vec<_>>(),
    )?;
    let raw = s.clone_htod(&record.raw_codes)?;
    let raw_scales = s.clone_htod(&record.raw_scales)?;
    let packed = s.clone_htod(&record.compressed_codes)?;
    let packed_scales = s.clone_htod(&record.compressed_scales)?;
    let mut ids = record.selected.clone();
    if control && !ids.is_empty() {
        ids.pop();
    }
    ids.resize(512, -1);
    let selected = s.clone_htod(&ids)?;
    let count = s.clone_htod(&[((record.position + 1) / record.ratio as usize) as u32])?;
    let sink = s.clone_htod(&record.sink)?;
    let inverse = s.clone_htod(&[1.0f32, 0.0].repeat(32))?;
    let slots = s.alloc_zeros::<i32>(128)?;
    let meta = s.clone_htod(&[
        record.position as i32,
        1,
        record.position as i32 + 1,
        (record.capacity as i32 * record.ratio as i32).max(record.position as i32 + 1),
        1,
        0,
        0,
        0,
    ])?;
    let out = s.clone_htod(&vec![bf16::from_f32(127.0); 64 * 512 + 16])?;
    let plan = IndexedAttentionPlan::new(
        indexed,
        IndexedInputs {
            window: LwaInputs {
                q: view(&q, &s, 0, [64, 512], [512, 1])?,
                k_codes: view(&raw, &s, 0, [128, 512], [512, 1])?,
                k_scales: view(&raw_scales, &s, 0, [128, 16], [16, 1])?,
                slot_ids: view(&slots, &s, 0, [128], [1])?,
                sink: view(&sink, &s, 0, [64], [1])?,
                inv_rotary: view(&inverse, &s, 0, [64], [1])?,
            },
            packed: view(&packed, &s, 0, [record.capacity, 256], [256, 1])?,
            scales: view(&packed_scales, &s, 0, [record.capacity, 32], [32, 1])?,
            selected: view(&selected, &s, 0, [1, 512], [512, 1])?,
            committed: view(&count, &s, 0, [1], [1])?,
            sequence: SeqRef {
                ptr: meta.device_ptr(&s).0,
            },
            ratio: record.ratio,
        },
        view(&out, &s, 0, [64, 512], [512, 1])?,
        0,
    )?;
    if graph {
        let captured = crate::backend::cuda::moe::testing::capture(&s, || {
            plan.run(&s)?;
            Ok(())
        })?;
        captured.launch()?;
    } else {
        plan.run(&s)?;
    }
    let got = s.clone_dtoh(&out)?;
    ensure!(
        got[64 * 512..].iter().all(|v| *v == bf16::from_f32(127.0)),
        "indexed attention output guard overwritten"
    );
    ensure!(
        record.output.len() == 64 * 512 && record.bound == 3.0 * record.spread,
        "indexed reference extent/freeze formula"
    );
    let reference: Vec<bf16> = record.output.iter().copied().map(bf16::from_bits).collect();
    let (maximum, _) = crate::numerics::verify::max_abs_rmse(
        "latent.indexed",
        &got[..reference.len()],
        &reference,
    )?;
    let defects = got[..reference.len()]
        .iter()
        .zip(&reference)
        .filter(|(actual, reference)| {
            (f64::from(actual.to_f32()) - f64::from(reference.to_f32())).abs() > record.bound
        })
        .count();
    let trace = s.clone_htod(&vec![
            f32::NAN;
            crate::backend::cuda::ops::attention::latent_window::certificate::TRACE_LEN
        ])?;
    let kernel = cubin::module(ctx, "latent_window_attention")?
        .load_function("latent_indexed_attention_trace")?;
    let v = plan.inputs;
    unsafe {
        s.launch_builder(&kernel)
            .arg(&v.window.q.ptr)
            .arg(&v.window.k_codes.ptr)
            .arg(&v.window.k_scales.ptr)
            .arg(&v.packed.ptr)
            .arg(&v.scales.ptr)
            .arg(&v.selected.ptr)
            .arg(&v.committed.ptr)
            .arg(&v.window.sink.ptr)
            .arg(&v.window.inv_rotary.ptr)
            .arg(&v.sequence.ptr)
            .arg(&plan.output.ptr)
            .arg(&plan.shape[0])
            .arg(&plan.shape[1])
            .arg(&plan.shape[2])
            .arg(&plan.shape[3])
            .arg(&plan.shape[4])
            .arg(&plan.shape[5])
            .arg(&plan.shape[6])
            .arg(&plan.scale)
            .arg(&trace.device_ptr(&s).0)
            .launch(plan.grid)?;
    }
    let traced = s.clone_dtoh(&out)?;
    ensure!(
        got.iter()
            .zip(&traced)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "indexed instrumentation changed output bits"
    );
    let mut stores = s.clone_dtoh(&trace)?;
    let prove = |candidate: &[f32]| {
        crate::backend::cuda::ops::attention::latent_window::certificate::prove(
            crate::backend::cuda::ops::attention::latent_window::certificate::Inputs {
                layer: record.layer,
                position: record.position,
                query: [&record.query, &record.query],
                sink: &record.sink,
                candidate,
                publisher,
                output: &got[..64 * 512],
                expected: &record.output,
            },
        )
    };
    let proof = prove(&stores)?;
    let chain_defects = proof.store_defects + proof.operand_defects;
    let exempt = if chain_defects == 0 { defects } else { 0 };
    let mut score_control = false;
    if record.layer == 2 && record.position == 1 && !graph && !control {
        stores[19 * 64] += 1.0;
        let mutant = prove(&stores)?;
        score_control = mutant.store_defects > 0;
        println!(
            "MIXED_ATTENTION_SCORE_CONTROL planted_qk_plus_one detected={score_control} store_defects={}",
            mutant.store_defects
        );
        ensure!(score_control, "indexed planted score control escaped");
    }
    ensure!(
        proof.output_differences >= defects,
        "indexed certificate output count mismatch"
    );
    Ok(Outcome {
        raw: defects,
        exempt,
        defects: if chain_defects == 0 {
            0
        } else {
            defects.max(chain_defects)
        },
        maximum,
        score_control,
    })
}

#[test]
#[ignore]
fn indexed_attention_publisher_gpu() -> Result<()> {
    ensure!(
        std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window required"
    );
    let path = std::env::var_os("D1_MIXED_REFERENCE").context("D1_MIXED_REFERENCE required")?;
    let path = std::path::PathBuf::from(path);
    let reference: Fixture = serde_json::from_slice(&std::fs::read(&path)?)?;
    ensure!(
        reference.reference_only && !reference.candidate_seen && !reference.cells.is_empty(),
        "mixed floor not reference-only"
    );
    let ctx = crate::backend::cuda::engine::cubin::test_context(0)?;
    let ops = LatentWindowAttention::new(&ctx)?;
    let mut defects = 0;
    let mut controls = std::collections::BTreeSet::new();
    let mut cases = 0;
    let mut raw = 0;
    let mut exempt = 0;
    let mut score_controls = 0;
    // 2026-10-29: rule-B chain certificates use actual stores; the reference floor is unchanged.
    for record in &reference.cells {
        let bytes = std::fs::read(
            path.parent()
                .context("mixed fixture parent")?
                .join(&record.reference_stores),
        )?;
        ensure!(
            bytes.len()
                == crate::backend::cuda::ops::attention::latent_window::certificate::TRACE_LEN * 4,
            "publisher store record extent"
        );
        let publisher: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        for graph in [false, true] {
            let result = cell(&ctx, &ops.indexed, record, graph, false, &publisher)?;
            println!(
                "MIXED_ATTENTION layer={} position={} graph={graph} max={:e} limit={:e} raw={} exempt={} defects={}",
                record.layer,
                record.position,
                result.maximum,
                record.bound,
                result.raw,
                result.exempt,
                result.defects
            );
            raw += result.raw;
            exempt += result.exempt;
            defects += result.defects;
            score_controls += usize::from(result.score_control);
            cases += 1;
        }
        if !record.selected.is_empty() && !controls.contains(&record.layer) {
            let result = cell(&ctx, &ops.indexed, record, false, true, &publisher)?;
            let bad = result.defects;
            let max = result.maximum;
            println!(
                "MIXED_ATTENTION_CONTROL layer={} position={} dropped_selected_position max={max:e} detected={}",
                record.layer,
                record.position,
                bad > 0
            );
            if bad > 0 {
                controls.insert(record.layer);
            }
        }
    }
    let owners: std::collections::BTreeSet<_> = reference.cells.iter().map(|c| c.layer).collect();
    println!(
        "MIXED_ATTENTION_RESULT cases={cases} raw={raw} exempt={exempt} defects={defects} score_controls={score_controls} controls={} owners={}",
        controls.len(),
        owners.len()
    );
    ensure!(
        controls == owners && score_controls == 1,
        "mixed attention wrong-selection control escaped"
    );
    ensure!(defects == 0, "mixed attention candidate DEFECT");
    Ok(())
}
