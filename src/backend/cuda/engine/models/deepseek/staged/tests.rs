use super::*;
use crate::backend::cuda::testing::capture;
use crate::format::trace::Trace;
use crate::generate::mtp::batched::BatchedBackend;
use crate::generate::mtp::transaction::Backend;

#[test]
#[ignore = "requires an admitted CUDA device"]
fn staged_prediction_rejects_nonfinite_rows() -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    let kernel = crate::backend::cuda::cubin::module(&device.ctx, "topk")?
        .load_function("finite_top_two_f32")?;
    let vocab = 129280usize;
    let mut scores = vec![0.0; vocab];
    let mut logits = s.alloc_zeros::<f32>(vocab)?;
    let mut record = s.alloc_zeros::<u32>(3)?;
    device.finish_upload()?;
    s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    let launched = staged_prediction(s, &kernel, &logits, &mut record);
    let captured = s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0));
    launched?;
    let graph = captured?.context("empty staged prediction graph")?;
    graph.upload()?;
    for replay in [false, true] {
        for fault in [
            None,
            Some(f32::NAN),
            Some(f32::INFINITY),
            Some(f32::NEG_INFINITY),
            Some(f32::NAN),
            None,
        ] {
            scores.fill(0.0);
            scores[7] = 2.0;
            scores[257] = 2.0;
            if let Some(v) = fault {
                scores[vocab - 1] = v;
            }
            s.memcpy_htod(&scores, &mut logits)?;
            if replay {
                graph.launch()?;
            } else {
                staged_prediction(s, &kernel, &logits, &mut record)?;
            }
            let id = s.clone_dtoh(&record.slice(..1))?[0];
            if fault.is_some() {
                ensure!(
                    id == (0x8000_0000 | (vocab - 1) as u32)
                        && validate_staged_predictions(&[7, id], vocab).is_err(),
                    "staged nonfinite control accepted"
                );
            } else {
                validate_staged_predictions(&[id], vocab)?;
                ensure!(id == 7, "staged tie or recovery mismatch");
            }
        }
    }
    scores.fill(f32::NAN);
    s.memcpy_htod(&scores, &mut logits)?;
    graph.launch()?;
    let id = s.clone_dtoh(&record.slice(..1))?[0];
    ensure!(
        id == 0x8000_0000 && validate_staged_predictions(&[id], vocab).is_err(),
        "all-NaN staged row accepted"
    );
    Ok(())
}

#[test]
#[ignore = "requires an admitted CUDA device"]
fn staged_direct_logit_rows_preserve_selected_prefix() -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    let vocab = 129280;
    let mut bank = StagedLogits::new(s, vocab)?;
    let mut canonical = s.alloc_zeros(vocab)?;
    let kernel = crate::backend::cuda::cubin::module(&device.ctx, "topk")?
        .load_function("finite_top_two_f32")?;
    let mut record = s.alloc_zeros(3)?;
    device.finish_upload()?;
    for rows in 1..=4 {
        let mut gold = Vec::new();
        let mut source = Vec::new();
        for row in 0..rows {
            let mut values: Vec<_> = (0..vocab)
                .map(|i| ((i * 13 + 29 * row) % 1009) as f32)
                .collect();
            values[31 + row * 103] = 9000.0;
            source.push(s.clone_htod(&values)?);
            gold.push(values);
        }
        s.synchronize()?;
        s.begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )?;
        for (row, input) in source.iter().enumerate() {
            let output = bank.output(&mut canonical, row, rows);
            s.memcpy_dtod(input, output)?;
            staged_prediction(s, &kernel, output, &mut record)?;
        }
        let graph = s
            .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
            .context("empty direct logit graph")?;
        for kept in 1..=rows {
            graph.launch()?;
            ensure!(
                s.clone_dtoh(&record.slice(..1))?[0] == (31 + (rows - 1) * 103) as u32,
                "last prediction mismatch"
            );
            ensure!(
                bank.read(s, &canonical, rows)? == gold.concat(),
                "verification bank mismatch"
            );
            bank.select(s, &mut canonical, kept, rows)?;
            ensure!(
                s.clone_dtoh(&canonical)? == gold[kept - 1],
                "selected canonical row mismatch"
            );
        }
        let mut saved = s.alloc_zeros(vocab)?;
        s.memcpy_dtod(&canonical, &mut saved)?;
        let origin = s.clone_dtoh(&canonical)?;
        s.memcpy_htod(&[f32::NAN], &mut source[rows - 1].slice_mut(vocab - 1..))?;
        graph.launch()?;
        let rejected = s.clone_dtoh(&record.slice(..1))?;
        ensure!(
            validate_staged_predictions(&rejected, vocab).is_err(),
            "invalid verified row accepted"
        );
        s.memcpy_dtod(&saved, &mut canonical)?;
        ensure!(
            s.clone_dtoh(&canonical)? == origin,
            "canonical rollback differs"
        );
        s.memcpy_htod(
            &gold[rows - 1][vocab - 1..],
            &mut source[rows - 1].slice_mut(vocab - 1..),
        )?;
        graph.launch()?;
        let accepted = s.clone_dtoh(&record.slice(..1))?;
        validate_staged_predictions(&accepted, vocab)?;
        ensure!(
            s.clone_dtoh(&canonical)? == gold[rows - 1],
            "clean graph replay after rollback differs"
        );
    }
    Ok(())
}

fn canonical(engine: &Engine) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    crate::backend::cuda::engine::models::deepseek::tests::composition_state(
        engine,
        engine.position,
        1,
        &mut bytes,
    )?;
    let s = &engine.device.stream;
    let state = engine
        .state
        .compressed
        .as_ref()
        .context("compressed state missing")?;
    for value in s.clone_dtoh(&state.generation)? {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    for kv in &state.kv {
        for values in [&kv.codes, &kv.scales, &kv.index_codes, &kv.index_scales] {
            bytes.extend(s.clone_dtoh(values)?);
        }
    }
    for index in &state.index {
        for value in s.clone_dtoh(&index.positions)? {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    for value in s.clone_dtoh(&state.candidates)? {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let hc = engine.hc.as_ref().context("mHC missing")?;
    crate::backend::cuda::copy::bits(s, &hc.stream, &mut bytes)?;
    for values in [&hc.carry, &hc.attn_pre].into_iter().flatten().chain([
        &hc.mix_pre,
        &hc.mix_post,
        &hc.mix_comb,
    ]) {
        for value in s.clone_dtoh(values)? {
            bytes.extend_from_slice(&value.to_bits().to_le_bytes());
        }
    }
    engine
        .spec
        .as_ref()
        .context("staged attachment missing")?
        .draft
        .state_bits(0, 128, &mut bytes)?;
    Ok(bytes)
}

fn byte_defects(label: &str, actual: &[u8], expected: &[u8]) -> Result<usize> {
    ensure!(actual.len() == expected.len(), "{label} comparison extent");
    let differences = actual
        .iter()
        .zip(expected)
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .collect::<Vec<_>>();
    println!(
        "DSPARK_STATE_COMPARE boundary={label} bytes={} byte_defects={} first={:?}",
        actual.len(),
        differences.len(),
        differences.first()
    );
    Ok(differences.len())
}

fn sequential_row(engine: &mut Engine, input: u32) -> Result<Vec<f32>> {
    let start = engine.position;
    engine.staged_verify(&[input], false)?;
    engine.inject_capture(1, start, None)?;
    engine.committed_prefix_ids.push(input);
    let s = &engine.device.stream;
    s.memcpy_htod(&[engine.position as i32], &mut engine.work.position)?;
    s.memcpy_htod(&[(engine.position + 1) as i32], &mut engine.work.length)?;
    engine
        .state
        .set_sequence(s, engine.position as u32, 1, engine.workspace_rows as u32)?;
    engine.decode_logits()
}

fn shared_weights(
    path: &Path,
    device: &Device,
    spec: &ModelSpec,
) -> Result<(CudaSlice<bf16>, CudaSlice<bf16>)> {
    let mapped = crate::format::checkpoint::MappedCheckpoint::open(path)?;
    let mut manifest = mapped.manifest(spec, crate::format::checkpoint::LoadPolicy::TextOnly)?;
    for (name, entry) in &mut manifest.entries {
        entry.load = name == "embed.weight" || name == "head.weight";
    }
    Ok(crate::backend::cuda::weights::checkpoint_mapped(
        &mapped,
        device,
        Some(&manifest),
        false,
        |l| {
            Ok((
                l.load(&[("embed.weight".into(), vec![129280, 5120])])?,
                l.load(&[("head.weight".into(), vec![129280, 5120])])?,
            ))
        },
    )?
    .0)
}

fn rejected_payload(engine: &Engine) -> Result<[Vec<u8>; 3]> {
    let s = &engine.device.stream;
    let mut payload: [Vec<u8>; 3] = std::array::from_fn(|_| Vec::new());
    for kv in &engine
        .state
        .compressed
        .as_ref()
        .context("compressed state missing")?
        .kv
    {
        if kv.ratio == 2 {
            for values in [&kv.codes, &kv.scales, &kv.index_codes, &kv.index_scales] {
                payload[0].extend(s.clone_dtoh(values)?);
            }
            for values in [&kv.tail_values, &kv.tail_scores] {
                for value in s.clone_dtoh(values)? {
                    payload[0].extend(value.to_bits().to_le_bytes());
                }
            }
        }
    }
    engine
        .deepseek_engram
        .as_ref()
        .context("Engram missing")?
        .service
        .write_history(&mut payload[1])?;
    let hc = engine.hc.as_ref().context("mHC missing")?;
    crate::backend::cuda::copy::bits(s, &hc.stream, &mut payload[2])?;
    Ok(payload)
}

#[test]
#[ignore = "GPU lease; FF_DS41_MODEL, D1_CENSUS_DOMAIN2, FLYINGFISH_RUNTIME_DIR"]
fn staged_target_prefix_gpu() -> Result<()> {
    ensure!(
        std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window required"
    );
    let path = PathBuf::from(std::env::var("FF_DS41_MODEL")?);
    let tokens: Vec<u32> =
        serde_json::from_slice(&std::fs::read(std::env::var("D1_CENSUS_DOMAIN2")?)?)?;
    ensure!(tokens.len() == 600, "frozen target gate token extent");
    let options = crate::generate::speculative::Options {
        device: 0,
        capacity: 640,
        chunk: None,
        count: 64,
        ignore_eos: true,
        backend: Settings {
            tree_builder: crate::backend::TreeBuilder::Waves,
            spec_budget: SpecBudget::Chain,
            spec_graph: true,
            draft_model: None,
            prefix_cache: false,
            kv_format: crate::generate::kv::KvFormat::Bf16,
            device_budget_gib: None,
            runtime_dir: Some(PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?)),
        },
    };
    let mut engine = Engine::load_mtp(&path, &options, 3, true)?;
    let mut defects = 0usize;
    let mut control = 0usize;
    let s = engine.device.stream.clone();
    for position in [127, 537] {
        engine.staged_prefill(&tokens[..position])?;
        engine.set_token(tokens[position])?;
        let inputs = &tokens[position..position + 4];
        if position == 127 {
            <Engine as Backend>::save(&mut engine, 2)?;
            let word = engine.weights.head.len() - 1;
            let original = s.clone_dtoh(&engine.weights.head.slice(word..))?;
            let pending = engine.pending_token;
            for graph in [false, true] {
                s.memcpy_htod(&[bf16::NAN], &mut engine.weights.head.slice_mut(word..))?;
                let result = engine.staged_verify(&inputs[..2], graph);
                s.memcpy_htod(&original, &mut engine.weights.head.slice_mut(word..))?;
                ensure!(
                    result.is_err_and(|e| e.to_string().contains("nonfinite staged logit"))
                        && engine.position == position
                        && engine.pending_token == pending,
                    "invalid staged logits changed the published cursor/token"
                );
                <Engine as Backend>::restore(&mut engine, false)?;
                engine.staged_verify(&inputs[..2], graph)?;
                <Engine as Backend>::restore(&mut engine, false)?;
            }
        }
        for rows in 2..=4 {
            <Engine as Backend>::save(&mut engine, rows)?;
            let mut states = Vec::new();
            let mut logits = Vec::new();
            let mut taps = Vec::new();
            for &input in &inputs[..rows] {
                logits.extend(sequential_row(&mut engine, input)?);
                taps.extend(
                    s.clone_dtoh(
                        &engine
                            .hidden_capture
                            .as_ref()
                            .context("taps missing")?
                            .values
                            .slice(..15360),
                    )?
                    .into_iter()
                    .flat_map(|value| value.to_bits().to_le_bytes()),
                );
                states.push(canonical(&engine)?);
            }
            <Engine as Backend>::restore(&mut engine, false)?;
            engine.staged_verify(&inputs[..rows], false)?;
            let eager =
                crate::backend::cuda::engine::models::deepseek::tests::composition_native_state(
                    &engine,
                )?;
            let spec = engine.spec.as_ref().context("staged attachment missing")?;
            let target = spec.staged.as_ref().context("target state missing")?;
            let actual = target.logits.read(
                &s,
                engine
                    .logits_f32
                    .as_ref()
                    .context("canonical logits missing")?,
                rows,
            )?;
            let actual: Vec<_> = actual
                .iter()
                .flat_map(|v| v.to_bits().to_le_bytes())
                .collect();
            let expected: Vec<_> = logits
                .iter()
                .flat_map(|v| v.to_bits().to_le_bytes())
                .collect();
            defects += byte_defects(
                &format!("p{position}.rows{rows}.logits"),
                &actual,
                &expected,
            )?;
            let actual_taps: Vec<_> = s
                .clone_dtoh(
                    &engine
                        .hidden_capture
                        .as_ref()
                        .context("taps missing")?
                        .values
                        .slice(..rows * 15360),
                )?
                .into_iter()
                .flat_map(|v| v.to_bits().to_le_bytes())
                .collect();
            defects += byte_defects(
                &format!("p{position}.rows{rows}.input_taps"),
                &actual_taps,
                &taps,
            )?;
            <Engine as Backend>::restore(&mut engine, false)?;
            for kept in 1..=rows {
                engine.staged_verify(&inputs[..rows], true)?;
                defects += byte_defects(
                    &format!("p{position}.rows{rows}.eager_graph"),
                    &crate::backend::cuda::engine::models::deepseek::tests::composition_native_state(&engine)?,
                    &eager,
                )?;
                let wrong = if position == 127 && rows == 4 && kept == 2 {
                    Some(rejected_payload(&engine)?)
                } else {
                    None
                };
                engine.staged_select(kept)?;
                <Engine as BatchedBackend>::repair_mtp(&mut engine, &inputs[..kept])?;
                let actual = canonical(&engine)?;
                defects += byte_defects(
                    &format!("p{position}.rows{rows}.kept{kept}"),
                    &actual,
                    &states[kept - 1],
                )?;
                if let Some(wrong) = wrong {
                    let actual = rejected_payload(&engine)?;
                    for ((wrong, actual), component) in
                        wrong
                            .iter()
                            .zip(&actual)
                            .zip(["ratio2", "Engram_history", "mHC"])
                    {
                        let differences =
                            byte_defects(&format!("wrong_prefix_{component}"), wrong, actual)?;
                        ensure!(
                            differences > 0,
                            "wrong-prefix {component} control is not discriminating"
                        );
                        control += differences;
                    }
                }
                if kept < rows {
                    let next = sequential_row(&mut engine, inputs[kept])?;
                    let next: Vec<_> = next
                        .iter()
                        .flat_map(|v| v.to_bits().to_le_bytes())
                        .collect();
                    defects += byte_defects(
                        &format!("p{position}.rows{rows}.kept{kept}.continuation_logits"),
                        &next,
                        &expected[kept * 129280 * 4..(kept + 1) * 129280 * 4],
                    )?;
                    defects += byte_defects(
                        &format!("p{position}.rows{rows}.kept{kept}.continuation_state"),
                        &canonical(&engine)?,
                        &states[kept],
                    )?;
                }
                <Engine as Backend>::restore(&mut engine, false)?;
            }
        }
    }
    let anchor = engine.token()?;
    let position = engine.position;
    let target = engine.spec.as_mut().context("staged attachment missing")?;
    let config = target.draft.config.clone();
    let mut cache = Vec::new();
    target.draft.state_bits(0, 128, &mut cache)?;
    let full = target.draft.propose_joint(
        engine.moe_slots.as_mut().context("target pool missing")?,
        anchor,
        engine.position,
        (engine.weights.embedding(), &engine.weights.head),
        Compute {
            ops: &engine.ops,
            blas: &mut engine.blas,
        },
        (false, None),
    )?;
    let eager_prefix = target.draft.propose_joint(
        engine.moe_slots.as_mut().context("target pool missing")?,
        anchor,
        engine.position,
        (engine.weights.embedding(), &engine.weights.head),
        Compute {
            ops: &engine.ops,
            blas: &mut engine.blas,
        },
        (false, Some(3)),
    )?;
    let eager = target.draft.staged_bits()?;
    let graph_prefix = target.draft.propose_joint(
        engine.moe_slots.as_mut().context("target pool missing")?,
        anchor,
        engine.position,
        (engine.weights.embedding(), &engine.weights.head),
        Compute {
            ops: &engine.ops,
            blas: &mut engine.blas,
        },
        (true, Some(3)),
    )?;
    defects += byte_defects(
        "streamed_staged_eager_graph",
        &target.draft.staged_bits()?,
        &eager,
    )?;
    ensure!(
        eager_prefix == full[..3] && graph_prefix == full[..3],
        "bounded staged head changed the full proposal prefix"
    );
    drop(engine);
    s.synchronize()?;
    let spec = ModelSpec::read(&path)?;
    let device = Device::new(0)?;
    let ops = Ops::new(&device.ctx)?;
    let closure = Rc::new(crate::backend::cuda::calibrate::closure::Closure::new(
        false,
        "native DSpark residency identity".into(),
    ));
    let mut blas = Blas::new(
        &device,
        &ops,
        &PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?),
        closure.clone(),
    )?;
    let mut resident = StagedDraft::resident(&path, &device, config, 640, 8, &mut blas)?;
    let (embedding, head) = shared_weights(&path, &device, &spec)?;
    ensure!(
        cache.len() == 3 * 128 * 528,
        "staged canonical cache extent"
    );
    for (ring, bytes) in resident
        .rings
        .iter_mut()
        .zip(cache.as_chunks::<{ 128 * 528 }>().0)
    {
        let mut codes = Vec::with_capacity(128 * 512);
        let mut scales = Vec::with_capacity(128 * 16);
        for row in bytes.as_chunks::<528>().0 {
            codes.extend_from_slice(&row[..512]);
            scales.extend_from_slice(&row[512..]);
        }
        device.stream.memcpy_htod(&codes, &mut ring.codes)?;
        device.stream.memcpy_htod(&scales, &mut ring.scales)?;
    }
    device.finish_upload()?;
    closure.freeze_fixed()?;
    resident.propose(
        anchor,
        position,
        (&embedding, &head),
        Compute {
            ops: &ops,
            blas: &mut blas,
        },
        None,
        None,
    )?;
    let resident_defects =
        byte_defects("staged_resident_streamed", &resident.test_bits()?, &eager)?;
    defects += resident_defects;
    println!(
        "DSPARK_TARGET_PREFIX positions=127,537 widths=3 prefixes=18 numerical_byte_defects={defects} wrong_prefix_control_bytes={control} streamed_staged_graph=true resident_streamed_byte_defects={resident_defects}"
    );
    ensure!(control > 0, "wrong-prefix control is not discriminating");
    if defects != 0 {
        println!("DEFECT DSPARK_TARGET_PREFIX byte_defects={defects}");
    }
    ensure!(defects == 0, "staged target prefix numerical DEFECT");
    println!(
        "PASS DSPARK_TARGET_PREFIX positions=127,537 widths=3 prefixes=18 eager_graph_bits=0 state_bits=0 wrong_prefix_detected=true"
    );
    Ok(())
}

#[test]
#[ignore = "requires a GPU window"]
fn staged_ring_copy_spans_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not granted")?;
    let d = Device::new(0)?;
    let s = &d.stream;
    let width = 512;
    let window = 128;
    let make = |rows| -> Result<LatentRing> {
        Ok(LatentRing {
            codes: s.alloc_zeros(rows * width)?,
            scales: s.alloc_zeros(rows * width / 32)?,
        })
    };
    let codes: Vec<_> = (0..window * width)
        .map(|i| ((i * 43 + 7) % 251) as u8)
        .collect();
    let scales: Vec<_> = (0..window * width / 32)
        .map(|i| ((i * 7 + 1) % 127) as u8)
        .collect();
    let mut ring = make(window)?;
    let mut saved = make(4)?;
    let fill = 0xfdu8;
    for (start, count) in [(0, 4), (124, 4), (125, 4), (127, 4), (128, 3), (129, 1)] {
        s.memcpy_htod(&codes, &mut ring.codes)?;
        s.memcpy_htod(&scales, &mut ring.scales)?;
        s.memcpy_htod(&vec![fill; 4 * width], &mut saved.codes)?;
        s.memcpy_htod(&vec![fill; 4 * width / 32], &mut saved.scales)?;
        copy_ring_rows(s, &ring, &mut saved, (start, 0), count, width)?;
        for (original, actual, stride) in [
            (&codes, s.clone_dtoh(&saved.codes)?, width),
            (&scales, s.clone_dtoh(&saved.scales)?, width / 32),
        ] {
            for r in 0..4 {
                let slot = (start + r) % window;
                let row = &actual[r * stride..(r + 1) * stride];
                if r < count {
                    ensure!(row == &original[slot * stride..(slot + 1) * stride]);
                } else {
                    ensure!(row.iter().all(|&b| b == fill));
                }
            }
        }
        for accepted in 0..=count {
            s.memcpy_htod(&vec![fill; codes.len()], &mut ring.codes)?;
            s.memcpy_htod(&vec![fill; scales.len()], &mut ring.scales)?;
            copy_ring_rows(
                s,
                &saved,
                &mut ring,
                (accepted, start + accepted),
                count - accepted,
                width,
            )?;
            for (original, actual, stride) in [
                (&codes, s.clone_dtoh(&ring.codes)?, width),
                (&scales, s.clone_dtoh(&ring.scales)?, width / 32),
            ] {
                for (slot, row) in actual.chunks_exact(stride).enumerate() {
                    if (accepted..count).any(|r| (start + r) % window == slot) {
                        ensure!(row == &original[slot * stride..(slot + 1) * stride]);
                    } else {
                        ensure!(row.iter().all(|&b| b == fill));
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "GPU lease; FF_DS41_MODEL, D1_CENSUS_DOMAIN2, FLYINGFISH_RUNTIME_DIR"]
fn staged_capacity_boundary_gpu() -> Result<()> {
    ensure!(
        std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window required"
    );
    let path = PathBuf::from(std::env::var("FF_DS41_MODEL")?);
    let tokens: Vec<u32> =
        serde_json::from_slice(&std::fs::read(std::env::var("D1_CENSUS_DOMAIN2")?)?)?;
    let capacity = 132;
    let prompt = tokens
        .get(..capacity - 4)
        .context("boundary prompt missing")?;
    crate::generate::mtp::check_request(prompt.len(), 3, capacity)?;
    for graph in [false, true] {
        let options = crate::generate::speculative::Options {
            device: 0,
            capacity,
            chunk: None,
            count: 3,
            ignore_eos: true,
            backend: Settings {
                tree_builder: crate::backend::TreeBuilder::Waves,
                spec_budget: SpecBudget::Chain,
                spec_graph: graph,
                draft_model: None,
                prefix_cache: false,
                kv_format: crate::generate::kv::KvFormat::Bf16,
                device_budget_gib: None,
                runtime_dir: Some(PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?)),
            },
        };
        let mut engine = Engine::load_mtp(&path, &options, 3, graph)?;
        ensure!(engine.capacity == capacity, "target capacity changed");
        engine.reset()?;
        let mut plain = vec![engine.prefill(prompt, None)?];
        let mut margin = f64::INFINITY;
        for row in 0..3 {
            if row != 0 {
                plain.push(engine.decode(false, None)?);
            }
            let (id, gap) = crate::numerics::verify::top_two(
                "staged.capacity.plain",
                &engine.decode_logits()?,
            )?;
            ensure!(Some(&id) == plain.last(), "plain prediction differs");
            margin = margin.min(gap);
        }
        let output = engine.generate_mtp_prepared(
            prompt,
            3,
            true,
            crate::generate::mtp::VerifyPolicy::Batched,
            graph,
            &mut |_, _| true,
        )?;
        ensure!(output.ids == plain, "boundary speculative tokens differ");
        ensure!(
            engine.position == prompt.len() + 2,
            "boundary target position"
        );
        ensure!(margin > 0.0, "boundary prediction has no margin");
        println!(
            "PASS DSPARK_CAPACITY_BOUNDARY graph={graph} capacity={capacity} prompt={} count=3 depth=3 ids={plain:?} plain_min_margin={margin:e}",
            prompt.len()
        );
    }
    Ok(())
}

fn census_begin() -> Result<()> {
    SUPPLY_CENSUS.with(|records| -> Result<()> {
        ensure!(records.borrow().is_none(), "supply census already active");
        *records.borrow_mut() = Some(Vec::new());
        Ok(())
    })?;
    crate::experts::disk::READ_CENSUS.with(|records| -> Result<()> {
        ensure!(records.borrow().is_none(), "file census already active");
        *records.borrow_mut() = Some(Vec::new());
        Ok(())
    })
}

fn census_take() -> Result<serde_json::Value> {
    let supply = SUPPLY_CENSUS
        .with(|records| records.borrow_mut().take())
        .context("supply census inactive")?;
    let reads = crate::experts::disk::READ_CENSUS
        .with(|records| records.borrow_mut().take())
        .context("file census inactive")?;
    Ok(serde_json::json!({
        "supply": supply, "file_reads": reads, "file_scope": "calling_thread_and_joined_native_disk_workers",
    }))
}

#[test]
fn staged_propose_selection_keeps_prefix_under_supply_census() -> Result<()> {
    census_begin()?;
    let check = (|| -> Result<()> {
        for depth in 1..=3 {
            let selection = propose::propose_selection(Some(depth));
            ensure!(
                matches!(selection, MarkovRows::Prefix(d) if d == depth),
                "supply census must not override Prefix({depth}) to Full"
            );
            let count = selection.count(5)?;
            ensure!(count == depth);
            let (token_extent, confidence_extent) = propose::census_draft_extents(count);
            ensure!(
                token_extent == 1 + depth && confidence_extent == depth,
                "depth={depth} must record anchor + {depth} proposals (got tokens={token_extent}, confidence={confidence_extent})"
            );
        }
        // Depth-1 boundary: tokens[0] is the anchor and tokens[1] is the sole proposal.
        ensure!(propose::census_draft_extents(1) == (2, 1));
        ensure!(matches!(
            propose::propose_selection(None),
            MarkovRows::Full(None)
        ));
        ensure!(propose::propose_selection(None).count(5)? == 5);
        ensure!(propose::propose_selection(Some(0)).count(5).is_err());
        ensure!(propose::propose_selection(Some(4)).count(5).is_err());
        Ok(())
    })();
    let _ = census_take()?;
    check
}

fn census_margin(logits: &[f32]) -> Result<serde_json::Value> {
    ensure!(logits.len() == 129280, "census full vocabulary extent");
    ensure!(
        logits.iter().all(|v| v.is_finite()),
        "census nonfinite logits"
    );
    let mut order: Vec<_> = (0..logits.len()).collect();
    order.select_nth_unstable_by(1, |&a, &b| {
        logits[b].partial_cmp(&logits[a]).unwrap().then(a.cmp(&b))
    });
    let (first, second) = (order[0], order[1]);
    Ok(serde_json::json!({
        "first_id": first, "second_id": second, "first": logits[first],
        "second": logits[second], "margin": logits[first] - logits[second],
    }))
}

#[test]
#[ignore = "requires a GPU window"]
fn staged_seed_rows_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not granted")?;
    let d = Device::new(0)?;
    d.finish_upload()?;
    let s = &d.stream;
    let ops = LatentWindowAttention::new(&d.ctx)?;
    let (w, h) = (128usize, 512usize);
    for rows in [1usize, 4, 64] {
        let mut x = s.alloc_zeros::<bf16>(rows * h)?;
        let hidden = 5120usize;
        let mut normalized = s.alloc_zeros::<bf16>(rows * hidden)?;
        let quant_buffers = || -> Result<LatentRing> {
            Ok(LatentRing {
                codes: s.alloc_zeros(rows * hidden)?,
                scales: s.alloc_zeros(rows * hidden / 32)?,
            })
        };
        let shared = quant_buffers()?;
        let separate = [quant_buffers()?, quant_buffers()?, quant_buffers()?];
        let quantize = |dst: &LatentRing| {
            ops.act_quant(
                s,
                view(
                    &normalized,
                    s,
                    0,
                    [rows as u32, hidden as u32],
                    [hidden as u64, 1],
                )?,
                &mut TensorMut(view(
                    &dst.codes,
                    s,
                    0,
                    [rows as u32, hidden as u32],
                    [hidden as u64, 1],
                )?),
                &mut TensorMut(view(
                    &dst.scales,
                    s,
                    0,
                    [rows as u32, (hidden / 32) as u32],
                    [(hidden / 32) as u64, 1],
                )?),
            )
        };
        let mut meta = s.alloc_zeros::<i32>(8)?;
        let sequence = SeqRef {
            ptr: meta.device_ptr(s).0,
        };
        let make = || -> Result<LatentRing> {
            Ok(LatentRing {
                codes: s.alloc_zeros(w * h)?,
                scales: s.alloc_zeros(w * h / 32)?,
            })
        };
        let a = [make()?, make()?, make()?];
        let b = [make()?, make()?, make()?];
        let write = |dst: &LatentRing, offset, n, pos| {
            ops.ring_write(
                s,
                view(&x, s, offset * h, [n as u32, h as u32], [h as u64, 1])?,
                pos,
                &mut TensorMut(view(&dst.codes, s, 0, [w as u32, h as u32], [h as u64, 1])?),
                &mut TensorMut(view(
                    &dst.scales,
                    s,
                    0,
                    [w as u32, (h / 32) as u32],
                    [(h / 32) as u64, 1],
                )?),
            )
        };
        let graph = capture(s, || {
            quantize(&shared)?;
            for stage in &separate {
                quantize(stage)?;
            }
            for (one, many) in a.iter().zip(&b) {
                for r in 0..rows {
                    write(
                        one,
                        r,
                        1,
                        Position::Sequence {
                            meta: sequence,
                            row: r as u32,
                        },
                    )?;
                }
                write(
                    many,
                    0,
                    rows,
                    Position::Sequence {
                        meta: sequence,
                        row: 0,
                    },
                )?;
            }
            Ok(())
        })?;
        for start in [127usize, 128, 129] {
            let values: Vec<_> = (0..rows * h)
                .map(|i| bf16::from_f32(((i * 17 + start) % 251) as f32 - 125.0))
                .collect();
            s.memcpy_htod(&values, &mut x)?;
            let input: Vec<_> = (0..rows * hidden)
                .map(|i| {
                    bf16::from_f32(
                        (((i * 31 + start) % 257) as f32 - 128.0)
                            * 2.0f32.powi(((i / 32 + start) % 8) as i32),
                    )
                })
                .collect();
            s.memcpy_htod(&input, &mut normalized)?;
            s.memcpy_htod(
                &[
                    start as i32,
                    rows as i32,
                    (start + rows) as i32,
                    640,
                    1,
                    0,
                    0,
                    0,
                ],
                &mut meta,
            )?;
            graph.launch()?;
            let shared_codes = s.clone_dtoh(&shared.codes)?;
            let shared_scales = s.clone_dtoh(&shared.scales)?;
            ensure!(
                shared_codes.iter().any(|&value| value != 0)
                    && shared_scales.windows(2).any(|pair| pair[0] != pair[1])
            );
            for original in &separate {
                ensure!(
                    s.clone_dtoh(&original.codes)? == shared_codes
                        && s.clone_dtoh(&original.scales)? == shared_scales
                );
            }
            for (one, many) in a.iter().zip(&b) {
                let codes = s.clone_dtoh(&many.codes)?;
                ensure!(
                    codes == s.clone_dtoh(&one.codes)?
                        && s.clone_dtoh(&many.scales)? == s.clone_dtoh(&one.scales)?
                );
                let slot = start % w;
                let other = (slot + 1) % w;
                ensure!(codes[slot * h..(slot + 1) * h] != codes[other * h..(other + 1) * h]);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "GPU lease; FF_DS41_MODEL, FF_DS41_CASE, FF_DS41_OUTPUT, FLYINGFISH_RUNTIME_DIR"]
fn staged_acceptance_census_gpu() -> Result<()> {
    use std::io::Write;
    ensure!(
        std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window required"
    );
    let case: serde_json::Value =
        serde_json::from_slice(&std::fs::read(std::env::var("FF_DS41_CASE")?)?)?;
    let depth = case["depth"].as_u64().context("census depth missing")? as usize;
    let mode = case["mode"].as_str().context("census mode missing")?;
    ensure!((1..=3).contains(&depth), "census depth outside1..3");
    ensure!(matches!(mode, "candidate" | "ordinary"), "census mode");
    ensure!(
        case["prefix"] == 536
            && case["count"] == 64
            && case["capacity"] == 640
            && case["graph"] == true,
        "frozen census shape differs"
    );
    let tokens: Vec<u32> = serde_json::from_slice(&std::fs::read(
        case["tokens"]
            .as_str()
            .context("census token path missing")?,
    )?)?;
    ensure!(tokens.len() == 600, "census frozen600ID extent");
    let output = PathBuf::from(std::env::var("FF_DS41_OUTPUT")?);
    std::fs::create_dir(&output)?;
    let mut journal = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output.join("rounds.jsonl"))?;
    let settings = Settings {
        tree_builder: crate::backend::TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: true,
        draft_model: None,
        prefix_cache: false,
        kv_format: crate::generate::kv::KvFormat::Bf16,
        device_budget_gib: None,
        runtime_dir: Some(PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?)),
    };
    let options = crate::generate::speculative::Options {
        device: 0,
        capacity: 640,
        chunk: None,
        count: 64,
        ignore_eos: false,
        backend: settings.clone(),
    };
    let path = PathBuf::from(std::env::var("FF_DS41_MODEL")?);
    let mut engine = if mode == "candidate" {
        Engine::load_mtp(&path, &options, depth, true)?
    } else {
        Engine::load(&path, 0, 640, None, settings)?
    };
    census_begin()?;
    let seed = if mode == "candidate" {
        engine.staged_prefill(&tokens[..536])?
    } else {
        engine.prefill(&tokens[..536], None)?
    };
    let prefill = census_take()?;
    let mut output_ids = vec![seed];
    let mut consumed_ids = Vec::new();
    let mut records = Vec::new();
    let mut defects = 0usize;
    if mode == "candidate" {
        let target = engine
            .spec
            .as_mut()
            .and_then(|s| s.staged.as_mut())
            .context("census target missing")?;
        target.census_last = Some(engine.device.stream.alloc_zeros(engine.config.vocab_size)?);
        engine.set_token(seed)?;
        while output_ids.len() < 64 && !engine.model_spec.eos.contains(&engine.token()?) {
            let position = engine.position;
            let anchor = engine.token()?;
            let remaining = 64 - output_ids.len();
            census_begin()?;
            let result = engine.staged_round(remaining, None)?;
            let supply = census_take()?;
            let r = &result.round;
            ensure!(!r.tokens.is_empty(), "census round made no progress");
            ensure!(
                r.consumed == r.accepted + 1,
                "census consumed prefix extent"
            );
            ensure!(r.tokens.len() == r.consumed, "census publication extent");
            let inputs: Vec<_> = std::iter::once(anchor)
                .chain(r.proposals.iter().copied())
                .take(r.consumed)
                .collect();
            consumed_ids.extend(inputs);
            output_ids.extend_from_slice(&r.tokens);
            let verify_rows = r.proposals.len() + 1;
            let logits = if result.verify_predictions.is_empty() {
                engine.decode_logits()?
            } else {
                let target = engine
                    .spec
                    .as_ref()
                    .and_then(|s| s.staged.as_ref())
                    .context("census target missing")?;
                target.logits.read(
                    &engine.device.stream,
                    target
                        .census_last
                        .as_ref()
                        .context("census last row missing")?,
                    verify_rows,
                )?
            };
            ensure!(
                logits.len() == verify_rows * 129280,
                "census verify logit extent"
            );
            let margins = logits
                .as_chunks::<129280>()
                .0
                .iter()
                .map(|row| census_margin(row))
                .collect::<Result<Vec<_>>>()?;
            let predictions = if result.verify_predictions.is_empty() {
                vec![engine.token()?]
            } else {
                result.verify_predictions.clone()
            };
            for (prediction, margin) in predictions.iter().zip(&margins) {
                defects += usize::from(margin["first_id"] != *prediction);
            }
            let record = serde_json::json!({
                "position": position, "anchor": anchor, "remaining": remaining,
                "proposals": r.proposals, "verify_predictions": predictions,
                "verify_margins": margins, "matched": r.matched, "accepted": r.accepted,
                "consumed": r.consumed, "emitted": r.tokens,
                "kept_verify_state": result.kept_verify_state, "traffic": supply,
            });
            writeln!(journal, "{record}")?;
            journal.flush()?;
            println!(
                "DSPARK_ACCEPTANCE_ROUND depth={depth} position={position} accepted={} consumed={} emitted={}",
                r.accepted,
                r.consumed,
                output_ids.len()
            );
            records.push(record);
        }
    } else {
        let candidate: serde_json::Value = serde_json::from_slice(&std::fs::read(
            case["candidate"]
                .as_str()
                .context("matched candidate path missing")?,
        )?)?;
        let expected: Vec<u32> = serde_json::from_value(candidate["output_ids"].clone())?;
        let consumed: Vec<u32> = serde_json::from_value(candidate["consumed_ids"].clone())?;
        ensure!(
            expected.len() == consumed.len() + 1 && expected.len() <= 64,
            "matched ordinary continuation extent"
        );
        ensure!(
            candidate["case"]["depth"] == depth && candidate["case"]["tokens"] == case["tokens"],
            "matched ordinary case differs"
        );
        defects += usize::from(seed != expected[0]);
        for (index, &input) in consumed.iter().enumerate() {
            let position = engine.position;
            engine.set_token(input)?;
            census_begin()?;
            let prediction = engine.decode(true, None)?;
            let supply = census_take()?;
            let margin = census_margin(&engine.decode_logits()?)?;
            defects += usize::from(prediction != expected[index + 1]);
            let record = serde_json::json!({
                "position": position, "input": input, "prediction": prediction,
                "expected": expected[index + 1], "margin": margin, "traffic": supply,
            });
            writeln!(journal, "{record}")?;
            journal.flush()?;
            records.push(record);
            output_ids.push(prediction);
            consumed_ids.push(input);
        }
    }
    let stopped_on_eos = engine.model_spec.eos.contains(&engine.token()?);
    let result = serde_json::json!({
        "case": case, "seed": seed, "prefill": prefill, "output_ids": output_ids,
        "consumed_ids": consumed_ids, "rounds": records, "defects": defects,
        "stopped_on_eos": stopped_on_eos, "timing": false,
    });
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output.join("result.json"))?;
    serde_json::to_writer(&mut file, &result)?;
    file.write_all(b"\n")?;
    println!(
        "DSPARK_ACCEPTANCE_CASE mode={mode} depth={depth} output_ids={} rounds={} defects={defects} eos={stopped_on_eos}",
        output_ids.len(),
        records.len()
    );
    if defects != 0 {
        println!("DEFECT DSPARK_ACCEPTANCE_CASE mode={mode} depth={depth} defects={defects}");
    }
    ensure!(defects == 0, "census numerical DEFECT");
    println!(
        "PASS DSPARK_ACCEPTANCE_CASE mode={mode} depth={depth} counts_saved=true timing=false"
    );
    Ok(())
}

fn taps(start: usize, rows: usize) -> Vec<bf16> {
    (start..start + rows)
        .flat_map(|row| {
            (0..15360).map(move |column| {
                bf16::from_f32(
                    ((row * 17 + column * 13 + (column / 5120) * 19) % 257) as f32 / 128.0 - 1.0,
                )
            })
        })
        .collect()
}

#[test]
#[ignore = "requires a GPU window"]
fn staged_depth_parent_chain_gpu() -> Result<()> {
    use crate::backend::cuda::cubin;
    use crate::backend::cuda::ops::common::flat;
    use crate::backend::cuda::ops::common::grid;
    use crate::backend::gpu::DevicePtrMut;
    crate::test_support::gpu_window("GPU window not granted")?;
    let d = Device::new(0)?;
    d.finish_upload()?;
    let s = &d.stream;
    let m = cubin::module(&d.ctx, "markov")?;
    let gather = m.load_function("guarded_parent_embedding")?;
    let sum = m.load_function("sum_argmax_f32")?;
    let project = cubin::module(&d.ctx, "gemm_skinny")?.load_function("gemm_skinny_bf16_f32")?;
    let (v, k) = (4099usize, 256usize);
    let chain = [7usize, 13, 19, 37, 63, 127, 131];
    let mut e = vec![bf16::ZERO; v * k];
    let mut w = e.clone();
    let one = if d.info.arch.fp16_stored_half() {
        bf16::from_bits(0x3c00)
    } else {
        bf16::ONE
    };
    for (idx, pair) in chain.windows(2).enumerate() {
        e[pair[0] * k + idx] = one;
        w[pair[1] * k + idx] = one;
    }
    let table = s.clone_htod(&e)?;
    let weights = s.clone_htod(&w)?;
    let mut parent = s.alloc_zeros::<bf16>(k)?;
    let base = s.alloc_zeros::<f32>(v)?;
    let bias = s.alloc_zeros::<f32>(v)?;
    let mut fault = s.alloc_zeros::<u32>(1)?;
    for mode in [
        MarkovRows::Full(None),
        MarkovRows::Prefix(1),
        MarkovRows::Prefix(2),
        MarkovRows::Prefix(3),
    ] {
        let count = mode.count(5)?;
        let mut ids = s.clone_htod(&[7u32, 999, 999, 999, 999, 999, 999])?;
        let mut scores = s.clone_htod(&vec![-777.0f32; 5 * v + 1])?;
        let mut run = || -> Result<()> {
            for (row, span) in mode.steps(5, v)? {
                unsafe {
                    s.launch_builder(&gather)
                        .arg(&table)
                        .arg(&ids.slice(row..row + 1))
                        .arg(&fault)
                        .arg(&mut parent)
                        .arg(&(k as i32))
                        .launch(flat(k))?;
                }
                Bf16F32Plan::bind(
                    project.clone(),
                    view(&parent, s, 0, [1, k as u32], [k as u64, 1])?,
                    view(&weights, s, 0, [v as u32, k as u32], [k as u64, 1])?,
                    view(&bias, s, 0, [1, v as u32], [v as u64, 1])?,
                )?
                .run(s)?;
                let mut plane = span.map(|span| scores.slice_mut(span));
                let output = plane.as_mut().map(|part| part.device_ptr_mut(s));
                let ptr = output.as_ref().map_or(0, |(ptr, _)| *ptr);
                unsafe {
                    s.launch_builder(&sum)
                        .arg(&base)
                        .arg(&bias)
                        .arg(&ptr)
                        .arg(&mut ids.slice_mut(row + 1..row + 2))
                        .arg(&(v as i32))
                        .arg(&mut fault)
                        .arg(&(row as u32))
                        .launch(grid(1, 1024))?;
                }
            }
            Ok(())
        };
        run()?;
        let graph = capture(s, run)?;
        for offset in [0usize, 1] {
            if offset == 1 {
                s.memcpy_htod(&[chain[1] as u32], &mut ids.slice_mut(..1))?;
                graph.launch()?;
            }
            let actual = s.clone_dtoh(&ids)?;
            ensure!(
                actual[1..=count]
                    .iter()
                    .copied()
                    .eq(chain[1 + offset..=count + offset]
                        .iter()
                        .map(|&id| id as u32))
            );
            ensure!(actual[1 + count..].iter().all(|&id| id == 999));
            let stored = s.clone_dtoh(&scores)?;
            ensure!(stored[5 * v] == -777.0);
            if matches!(mode, MarkovRows::Full(_)) {
                for r in 0..5 {
                    ensure!(stored[r * v + chain[r + 1 + offset]] == 1.0);
                }
            } else {
                ensure!(stored.iter().all(|&x| x == -777.0));
            }
        }
    }
    ensure!(MarkovRows::Prefix(0).count(5).is_err() && MarkovRows::Prefix(4).count(5).is_err());
    Ok(())
}

#[test]
#[ignore = "requires a GPU window and the Turing operator images"]
fn staged_head_physical_operands_gpu() -> Result<()> {
    use crate::backend::cuda::cubin;
    crate::test_support::gpu_window("GPU window not granted")?;
    let d = Device::new(0)?;
    let s = &d.stream;
    let sm = cubin::capability(&d.ctx)?;
    let image = |name: &str| -> Result<_> {
        if sm == 75 {
            return cubin::module(&d.ctx, name);
        }
        let dir = std::path::PathBuf::from(
            std::env::var_os("FF_STAGED_SM75_PTX").context("Turing PTX directory")?,
        );
        Ok(d.ctx.load_module(cudarc::nvrtc::Ptx::from_file(
            dir.join(format!("{name}.ptx")),
        ))?)
    };
    let module = image("gemm_skinny")?;
    let mut half = StagedHalfHead {
        cast: cubin::module(&d.ctx, "q38_common")?.load_function("checked_bf16_to_f16_words")?,
        shared_projection: module.load_function("gemm_skinny_bf16_weight_f16_input_f32")?,
        projection_fault:
            crate::backend::cuda::ops::linear::skinny_fault::StoreFault::for_operation(
                module.clone(),
                s,
                "staged shared head projection",
            )
            .ok(),
        fault: s.alloc_zeros(1)?,
        input: s.alloc_zeros(5 * 5120)?,
    };
    let physical_projection = module.load_function("gemm_skinny_bf16_f32")?;
    ensure!(check_shared_head_words(&0x477fu16.to_le_bytes()).is_ok());
    for word in [0x4780u16, 0xc780, 0x7f80, 0xffc0] {
        ensure!(check_shared_head_words(&word.to_le_bytes()).is_err());
    }
    for (rows, n, k) in [(5usize, 33usize, 5120usize), (1, 129280, 256)] {
        let mut w = vec![bf16::ZERO; n * k];
        let mut x = vec![bf16::ZERO; rows * k];
        for (r, row) in x.chunks_exact_mut(k).enumerate() {
            row[13] = bf16::from_f32((r + 1) as f32);
        }
        for (col, row) in w.chunks_exact_mut(k).enumerate() {
            row[13] = bf16::from_f32((col % 29) as f32 - 14.0);
        }
        let xb = s.clone_htod(&x)?;
        let mut wb = s.clone_htod(&w)?;
        let y = s.clone_htod(&vec![999.0f32; rows * n + 1])?;
        half.activation(s, &xb, rows * k)?;
        ensure!(s.clone_dtoh(&half.fault)? == [0]);
        for convert in [false, true] {
            let entry = if convert {
                half.weight(s, "markov.weight", &mut wb)?;
                &physical_projection
            } else {
                &half.shared_projection
            };
            Bf16F32Plan::bind(
                entry.clone(),
                view(&half.input, s, 0, [rows as u32, k as u32], [k as u64, 1])?,
                view(&wb, s, 0, [n as u32, k as u32], [k as u64, 1])?,
                view(&y, s, 0, [rows as u32, n as u32], [n as u64, 1])?,
            )?
            .run(s)?;
            let actual = s.clone_dtoh(&y)?;
            for (r, row) in actual[..rows * n].chunks_exact(n).enumerate() {
                ensure!(
                    row.iter()
                        .enumerate()
                        .all(|(col, &a)| a == (r + 1) as f32 * ((col % 29) as f32 - 14.0))
                );
            }
            ensure!(actual[rows * n] == 999.0);
        }
        let mut bad_w = vec![bf16::ZERO; n * k];
        for word in [
            bf16::from_f32(65280.0),
            bf16::from_f32(65536.0),
            bf16::from_f32(-73728.0),
            bf16::NAN,
            bf16::INFINITY,
        ] {
            bad_w[0] = word;
            s.memcpy_htod(&bad_w, &mut wb)?;
            let call = crate::backend::cuda::ops::common::run_fp16_fault(
                &half.projection_fault,
                s,
                || {
                    Bf16F32Plan::bind(
                        half.shared_projection.clone(),
                        view(&half.input, s, 0, [rows as u32, k as u32], [k as u64, 1])?,
                        view(&wb, s, 0, [n as u32, k as u32], [k as u64, 1])?,
                        view(&y, s, 0, [rows as u32, n as u32], [n as u64, 1])?,
                    )?
                    .run(s)
                },
            );
            if half.projection_fault.is_some()
                && (!word.is_finite() || word.to_f32().abs() > 65504.0)
            {
                let err = call.expect_err("staged shared head weight decode overflow escaped");
                ensure!(
                    format!("{err:#}").contains("staged shared head projection"),
                    "unexpected staged projection fault: {err:#}"
                );
            } else {
                call?;
            }
        }
    }
    let confidence = image("markov")?.load_function("concat_dot")?;
    let (rows, width, rank, vocab) = (5usize, 5120usize, 256usize, 17usize);
    let word = |value: f32| half::f16::from_f32(value).to_bits();
    let mut hidden = vec![0u16; rows * width];
    for (r, row) in hidden.chunks_exact_mut(width).enumerate() {
        row[3] = word((r + 1) as f32);
    }
    let mut embeddings = vec![0u16; vocab * rank];
    for (v, row) in embeddings.chunks_exact_mut(rank).enumerate() {
        row[7] = word(2.0 * v as f32 - 8.0);
    }
    let mut weights = vec![0u16; width + rank];
    weights[3] = word(-2.0);
    weights[width + 7] = word(1.0);
    let hidden = s.clone_htod(&hidden)?;
    let embeddings = s.clone_htod(&embeddings)?;
    let weights = s.clone_htod(&weights)?;
    let anchor = s.clone_htod(&[1u32])?;
    let parents = s.clone_htod(&[2u32, 3, 4, 5, 6])?;
    let mut logits = s.clone_htod(&[999.0f32; 6])?;
    for fault in [0u32, 1] {
        s.memcpy_htod(&[fault], &mut half.fault)?;
        unsafe {
            s.launch_builder(&confidence)
                .arg(&hidden)
                .arg(&embeddings)
                .arg(&anchor)
                .arg(&parents)
                .arg(&weights)
                .arg(&mut logits)
                .arg(&(rows as i32))
                .arg(&(width as i32))
                .arg(&(rank as i32))
                .arg(&(vocab as i32))
                .arg(&half.fault)
                .launch(crate::backend::cuda::ops::common::grid(rows + 1, 256))?;
        }
        let result = s.clone_dtoh(&logits)?;
        ensure!(result[rows] == 999.0);
        if fault == 0 {
            ensure!(result[..rows] == [-8.0; 5]);
        } else {
            ensure!(result[..rows].iter().all(|x| x.is_nan()));
        }
    }
    s.memset_zeros(&mut half.fault)?;
    let subnormals = s.clone_htod(&[
        bf16::from_bits(0x3300),
        bf16::from_bits(0x3301),
        bf16::from_bits(0xb301),
    ])?;
    half.activation(s, &subnormals, 3)?;
    let rounded = s.clone_dtoh(&half.input.slice(..3))?;
    ensure!(rounded.iter().map(|x| x.to_bits()).eq([0, 1, 0x8001]));
    let unit = s.clone_htod(&[bf16::ONE])?;
    half.activation(s, &unit, 1)?;
    ensure!(s.clone_dtoh(&half.input.slice(..1))?[0].to_bits() == 0x3c00);
    let mut bad = s.clone_htod(&[bf16::from_f32(-65536.0)])?;
    ensure!(
        half.weight(s, "mtp.2.markov_head.head.weight", &mut bad)
            .is_err()
    );
    s.memset_zeros(&mut half.fault)?;
    let live = s.clone_htod(&[bf16::from_f32(65536.0)])?;
    half.activation(s, &live, 1)?;
    ensure!(s.clone_dtoh(&half.fault)? == [1]);
    Ok(())
}

fn outputs(draft: &StagedDraft) -> Result<Trace> {
    let (b, h, v) = (
        draft.config.block_size,
        draft.config.hidden_size,
        draft.config.vocab_size,
    );
    let mut trace = Trace::default();
    let mut t = Some(&mut trace);
    bf_trace(
        &draft.stream,
        &mut t,
        "final_norm.0",
        vec![1, b, h],
        &draft.n,
    )?;
    fp_trace(
        &draft.stream,
        &mut t,
        "base_head.0",
        vec![1, b, v],
        &draft.base,
    )?;
    fp_trace(
        &draft.stream,
        &mut t,
        "output.0.1",
        vec![1, b, v],
        &draft.scores,
    )?;
    fp_trace(
        &draft.stream,
        &mut t,
        "output.0.2",
        vec![1, b],
        &draft.confidences,
    )?;
    trace.add(
        "output.0.0".into(),
        vec![1, b + 1],
        draft
            .stream
            .clone_dtoh(&draft.tokens)?
            .into_iter()
            .map(|id| id as f32)
            .collect(),
    )?;
    Ok(trace)
}

#[test]
#[ignore = "GPU lease; FF_DS41_MODEL, FF_MARKOV_FIXTURES, FF_DS41_OUTPUT and FLYINGFISH_RUNTIME_DIR"]
fn staged_native_body_gpu() -> Result<()> {
    ensure!(
        std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window required"
    );
    let path = PathBuf::from(std::env::var("FF_DS41_MODEL")?);
    let fixtures = PathBuf::from(std::env::var("FF_MARKOV_FIXTURES")?);
    let output = PathBuf::from(std::env::var("FF_DS41_OUTPUT")?);
    std::fs::create_dir(&output)?;
    let frozen: serde_json::Value = serde_json::from_slice(&std::fs::read(
        fixtures.join("reference-tolerances-r2.json"),
    )?)?;
    ensure!(
        frozen["factor"] == 2
            && frozen["tolerances_frozen"] == true
            && frozen["candidate_seen"] == false,
        "native body requires frozen r2"
    );
    let projection: serde_json::Value = serde_json::from_slice(&std::fs::read(
        fixtures.join("main-projection-contract-r2.json"),
    )?)?;
    ensure!(
        projection["factor"] == 2 && projection["other_predicates_changed"] == false,
        "native projection certificate contract"
    );
    let spec = ModelSpec::read(&path)?;
    let config = DraftConfig::read(&path, &spec.config())?;
    ensure!(
        config.staged.is_some() && config.block_size == 5 && config.num_hidden_layers == 3,
        "native three-stage geometry"
    );
    let device = Device::new(0)?;
    let ops = Ops::new(&device.ctx)?;
    let closure = Rc::new(crate::backend::cuda::calibrate::closure::Closure::new(
        false,
        "native DSpark fixed plans".into(),
    ));
    let runtime = PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?);
    let mut blas = Blas::new(&device, &ops, &runtime, closure.clone())?;
    let mut draft = StagedDraft::resident(&path, &device, config, 640, 8, &mut blas)?;
    let (embedding, head) = shared_weights(&path, &device, &spec)?;
    device.finish_upload()?;
    let frequency: serde_json::Value = serde_json::from_slice(&std::fs::read(
        fixtures.join("rotary-frequency-reference-r1.json"),
    )?)?;
    ensure!(
        frequency["theta"].as_f64() == Some(f64::from(spec.rope_theta))
            && frequency["rotary_dim"].as_u64() == Some(u64::from(spec.rotary_dim)),
        "rotary frequency fixture geometry"
    );
    let expected: Vec<u32> = frequency["expected_bits"]
        .as_array()
        .context("rotary frequency fixture values")?
        .iter()
        .map(|value| {
            u32::try_from(value.as_u64().context("rotary frequency bits")?)
                .context("rotary frequency bit extent")
        })
        .collect::<Result<_>>()?;
    ensure!(expected.len() == 32, "rotary frequency fixture width");
    let old = rotary_inv_freq(
        &spec,
        spec.deepseek_v41.as_ref().context("rotary geometry")?,
        0,
    )?;
    let control = old
        .iter()
        .zip(&expected)
        .filter(|(value, bits)| value.to_bits() != **bits)
        .count();
    ensure!(control == 2, "CPU frequency control did not discriminate");
    for inverse in &draft.mixer.inv_freq {
        let actual = device.stream.clone_dtoh(inverse)?;
        ensure!(
            actual.len() == expected.len()
                && actual.iter().zip(&expected).all(|(a, b)| a.to_bits() == *b),
            "native rotary frequency bit defect"
        );
    }
    println!(
        "PASS DSPARK_BODY_ROTARY_FREQUENCIES stages=3 values=32 bit_defects=0 old_control={control}"
    );
    closure.freeze_fixed()?;
    let s = &device.stream;
    let mut graph_defects = 0usize;
    let mut projection_defects = 0usize;
    let mut hc_defects = 0usize;
    let mut controls = 0usize;
    for p in [1usize, 127, 128, 129, 537] {
        draft.reset_setup()?;
        for start in (0..p).step_by(8) {
            let rows = 8.min(p - start);
            let input = s.clone_htod(&taps(start, rows))?;
            draft.inject(
                &input,
                rows,
                start,
                None,
                Compute {
                    ops: &ops,
                    blas: &mut blas,
                },
                None,
            )?;
        }
        let mut trace = Trace::default();
        trace.set_device(&device.info.name)?;
        draft.cache_trace(&mut Some(&mut trace), "cache_before")?;
        let input = s.clone_htod(&taps(p, 1))?;
        draft.inject(
            &input,
            1,
            p,
            None,
            Compute {
                ops: &ops,
                blas: &mut blas,
            },
            Some(&mut trace),
        )?;
        let reference: serde_json::Value = serde_json::from_slice(&std::fs::read(
            fixtures.join(format!("fixtures-r1/data/p{p}-repeat0/manifest.json")),
        )?)?;
        let anchor_info = &reference["input.anchor.0"];
        let bytes = std::fs::read(
            fixtures
                .join(format!("fixtures-r1/data/p{p}-repeat0"))
                .join(
                    anchor_info["file"]
                        .as_str()
                        .context("anchor fixture path")?,
                ),
        )?;
        let anchor = u32::try_from(i64::from_le_bytes(
            bytes
                .try_into()
                .map_err(|_| anyhow::anyhow!("anchor fixture extent"))?,
        ))?;
        let proposals = draft.propose(
            anchor,
            p + 1,
            (&embedding, &head),
            Compute {
                ops: &ops,
                blas: &mut blas,
            },
            Some(&mut trace),
            None,
        )?;
        ensure!(
            trace.names().len() == 90,
            "native boundary inventory {}",
            trace.names().len()
        );
        let mut router = Trace::default();
        router.set_device(&device.info.name)?;
        let mut ffn = Trace::default();
        ffn.set_device(&device.info.name)?;
        let mut boundaries = Trace::default();
        boundaries.set_device(&device.info.name)?;
        for name in trace.names() {
            let destination = if name.contains(".ffn_projections.") {
                &mut ffn
            } else if name.ends_with(".route_logits") {
                &mut router
            } else {
                &mut boundaries
            };
            destination.add(
                name.to_owned(),
                trace.shape(name)?.to_vec(),
                trace.values(name)?,
            )?;
        }
        ensure!(router.names().len() == 3, "native router inventory");
        ensure!(ffn.names().len() == 12, "native FFN projection inventory");
        ffn.save(&output.join(format!("p{p}-ffn.safetensors")))?;
        router.save(&output.join(format!("p{p}-router.safetensors")))?;
        trace = boundaries;
        ensure!(
            trace.names().len() == 75,
            "native frozen boundary inventory"
        );
        let limits = frozen["positions"]
            .as_array()
            .context("body numerical positions")?
            .iter()
            .find(|entry| entry["position"].as_u64() == Some(p as u64))
            .context("body numerical position missing")?;
        for component in 0..3 {
            let name = format!("stage0.mix.attn.0.{component}");
            let boundary = &reference[&name];
            let bytes = std::fs::read(
                fixtures
                    .join(format!("fixtures-r1/data/p{p}-repeat0"))
                    .join(boundary["file"].as_str().context("mHC reference payload")?),
            )?;
            ensure!(bytes.len().is_multiple_of(4), "mHC reference F32 extent");
            let expected: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|value| f32::from_le_bytes(*value))
                .collect();
            let actual = trace.values(&name)?;
            ensure!(
                !actual.is_empty()
                    && actual.len() == expected.len()
                    && actual
                        .iter()
                        .chain(&expected)
                        .all(|value| value.is_finite()),
                "mHC finite/shape gate"
            );
            let maximum = actual
                .iter()
                .zip(&expected)
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
                .fold(0.0f64, f64::max);
            let rms = (actual
                .iter()
                .zip(&expected)
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                .sum::<f64>()
                / actual.len() as f64)
                .sqrt();
            let unequal = actual
                .iter()
                .zip(&expected)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let band = &limits["boundaries"][&name];
            let max_limit = band["max_abs"].as_f64().context("mHC maximum band")?;
            let rms_limit = band["rmse"].as_f64().context("mHC RMS band")?;
            let bitwise = band["zero_spread_requires_bitwise_equal"]
                .as_bool()
                .context("mHC zero-spread predicate")?;
            let passed = maximum <= max_limit && rms <= rms_limit && (!bitwise || unequal == 0);
            hc_defects += usize::from(!passed);
            println!(
                "DSPARK_BODY_MHC_CERTIFICATE position={p} component={component} max_abs={maximum} max_limit={max_limit} rmse={rms} rmse_limit={rms_limit} unequal_values={unequal} pass={passed}"
            );
        }
        let expected = projection["positions"]
            .as_array()
            .context("projection certificate positions")?
            .iter()
            .find(|entry| entry["position"].as_u64() == Some(p as u64))
            .context("projection certificate position missing")?["expected"]
            .as_array()
            .context("projection certificate values")?;
        let actual = trace.values("main_proj.0")?;
        ensure!(
            actual.len() == 5120 && expected.len() == actual.len(),
            "projection certificate extent"
        );
        let mut unequal = 0;
        for (actual, expected) in actual.iter().zip(expected) {
            let expected = expected.as_f64().context("projection certificate scalar")? as f32;
            unequal += usize::from(actual.to_bits() != expected.to_bits());
        }
        projection_defects += unequal;
        println!("DSPARK_BODY_MAIN_CERTIFICATE position={p} values=5120 unequal_values={unequal}");
        trace.save(&output.join(format!("p{p}-eager.safetensors")))?;
        let mut primitives = Trace::default();
        primitives.set_device(&device.info.name)?;
        let captured = std::mem::take(&mut *draft.mixer.query_stores.borrow_mut());
        ensure!(captured.len() == 27, "staged attention primitive inventory");
        for (name, values) in captured {
            ensure!(
                values.len().is_multiple_of(5),
                "staged primitive row extent"
            );
            primitives.add(
                name,
                vec![1, 5, values.len() / 5],
                values.into_iter().map(bf16::to_f32).collect(),
            )?;
        }
        primitives.save(&output.join(format!("p{p}-attention.safetensors")))?;
        let mut before = Vec::new();
        draft.state_bits(0, 128, &mut before)?;
        let anchor_device = s.clone_htod(&[anchor])?;
        let position = s.clone_htod(&[(p + 1) as i32])?;
        let graph = capture(s, || {
            draft.propose_device(
                &anchor_device,
                &position,
                p + 1,
                (&embedding, &head),
                Compute {
                    ops: &ops,
                    blas: &mut blas,
                },
            )
        })?;
        for buffer in [
            &mut draft.x,
            &mut draft.n,
            &mut draft.qkv,
            &mut draft.out,
            &mut draft.parent,
        ] {
            s.memcpy_htod(&vec![bf16::NAN; buffer.len()], buffer)?;
        }
        for buffer in [
            &mut draft.base,
            &mut draft.bias,
            &mut draft.scores,
            &mut draft.confidences,
        ] {
            s.memcpy_htod(&vec![f32::NAN; buffer.len()], buffer)?;
        }
        s.memcpy_htod(&vec![u32::MAX; draft.tokens.len()], &mut draft.tokens)?;
        graph.launch()?;
        let mut replay = outputs(&draft)?;
        replay.set_device(&device.info.name)?;
        for name in replay.names() {
            let expected = trace.values(name)?;
            let actual = replay.values(name)?;
            let defects = expected
                .iter()
                .zip(&actual)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            graph_defects += defects;
            println!(
                "DSPARK_BODY_GRAPH position={p} boundary={name} words={} bit_defects={defects}",
                expected.len()
            );
        }
        replay.save(&output.join(format!("p{p}-graph.safetensors")))?;
        let mut after = Vec::new();
        draft.state_bits(0, 128, &mut after)?;
        graph_defects += before.iter().zip(&after).filter(|(a, b)| a != b).count();
        ensure!(
            before.len() == after.len(),
            "canonical state extent changed"
        );
        if p == 128 {
            let wrong = s.clone_htod(&taps(p - 1, 1))?;
            draft.inject(
                &wrong,
                1,
                p,
                None,
                Compute {
                    ops: &ops,
                    blas: &mut blas,
                },
                None,
            )?;
            let mut perturbed = Vec::new();
            draft.state_bits(0, 128, &mut perturbed)?;
            let per_stage = before.len() / 3;
            for stage in 0..3 {
                let lo = stage * per_stage;
                let differing = before[lo..lo + per_stage]
                    .iter()
                    .zip(&perturbed[lo..lo + per_stage])
                    .filter(|(a, b)| a != b)
                    .count();
                controls += usize::from(differing > 0);
                println!("DSPARK_BODY_WRONG_SOURCE stage={stage} differing_bytes={differing}");
            }
        }
        println!(
            "DSPARK_BODY_CASE position={p} proposals={proposals:?} graph_defects={graph_defects}"
        );
    }
    println!(
        "DSPARK_BODY_EXPORTED cases=5 graph_cases=5 graph_bit_defects={graph_defects} controls={controls} body_numerics=external_frozen_validator"
    );
    ensure!(
        graph_defects == 0 && controls == 3,
        "native body graph/control defect"
    );
    println!("PASS DSPARK_BODY_GRAPH cases=5 graph_cases=5 wrong_source_stages=3");
    ensure!(
        projection_defects == 0,
        "native main projection numerical DEFECT"
    );
    println!("PASS DSPARK_BODY_MAIN_CERTIFICATES positions=5 unequal_values=0");
    ensure!(hc_defects == 0, "native mHC original-r2 numerical DEFECT");
    println!("PASS DSPARK_BODY_MHC_CERTIFICATES positions=5 components=3 original_r2=true");
    Ok(())
}

#[test]
#[ignore = "requires a GPU window"]
fn staged_router_storage_gpu() -> Result<()> {
    use crate::backend::cuda::cubin;
    use crate::backend::cuda::ops::blas::linear_f32_on;
    use crate::backend::cuda::ops::common::flat;
    use cudarc::cublas::CudaBlas;
    crate::test_support::gpu_window("GPU window not granted")?;
    let d = Device::new(0)?;
    let s = &d.stream;
    let module = cubin::module(&d.ctx, "vision_ops")?;
    let cast = module.load_function("bf16_words_to_f32")?;
    let half = module.load_function("vision_upcast_f16_to_f32")?;
    let blas = CudaBlas::new(s.clone())?;
    let (h, rows, experts) = (5120usize, 5usize, 128usize);
    let route = RouteOps::new(&d.ctx, s, experts as u32, rows)?;
    let route_ids = s.alloc_zeros::<i32>(rows * 3)?;
    let route_weights = s.alloc_zeros::<f32>(rows * 3)?;
    let bias = s.alloc_zeros::<f32>(rows * experts)?;
    let input: Vec<_> = (0..rows * h)
        .map(|i| bf16::from_f32(((i / h + i % h) % 13) as f32 - 6.0))
        .collect();
    let x = s.clone_htod(&input)?;
    let mut xf = s.alloc_zeros::<f32>(x.len())?;
    let mut wf = s.alloc_zeros::<f32>(experts * h)?;
    let out = s.alloc_zeros::<f32>(rows * experts)?;
    unsafe {
        s.launch_builder(&cast)
            .arg(&x)
            .arg(&mut xf)
            .arg(&(x.len() as u32))
            .launch(flat(x.len()))?;
    }
    ensure!(
        s.clone_dtoh(&xf)?
            .iter()
            .zip(&input)
            .all(|(a, b)| *a == b.to_f32())
    );
    let unit = s.clone_htod(&[bf16::ONE])?;
    let mut negative = s.alloc_zeros::<f32>(1)?;
    unsafe {
        s.launch_builder(&half)
            .arg(&unit)
            .arg(&mut negative)
            .arg(&1u32)
            .launch(flat(1))?;
    }
    ensure!(s.clone_dtoh(&negative)? == [1.875]);
    for stage in 0..3 {
        let col = |e: usize| (e * 29 + stage * 37) % h;
        let mut weights = vec![bf16::ZERO; experts * h];
        for e in 0..experts {
            weights[e * h + col(e)] = bf16::from_f32(e as f32 + 1.0);
        }
        let w = s.clone_htod(&weights)?;
        unsafe {
            s.launch_builder(&cast)
                .arg(&w)
                .arg(&mut wf)
                .arg(&(w.len() as u32))
                .launch(flat(w.len()))?;
        }
        linear_f32_on(
            &blas,
            view(&wf, s, 0, [experts as u32, h as u32], [h as u64, 1])?,
            view(&xf, s, 0, [rows as u32, h as u32], [h as u64, 1])?,
            &mut TensorMut(view(
                &out,
                s,
                0,
                [rows as u32, experts as u32],
                [experts as u64, 1],
            )?),
        )?;
        route.topk_noaux_f32::<_, true>(
            view(
                &out,
                s,
                0,
                [rows as u32, experts as u32],
                [experts as u64, 1],
            )?,
            Some(view(
                &bias,
                s,
                0,
                [rows as u32, experts as u32],
                [experts as u64, 1],
            )?),
            &mut TensorMut(view(&route_ids, s, 0, [rows as u32, 3], [3, 1])?),
            &mut TensorMut(view(&route_weights, s, 0, [rows as u32, 3], [3, 1])?),
            RouterScore::SqrtSoftplus,
            1.5,
        )?;
        let chosen = s.clone_dtoh(&route_ids)?;
        let actual = s.clone_dtoh(&out)?;
        for row in 0..rows {
            let expected: Vec<_> = (0..experts)
                .map(|e| input[row * h + col(e)].to_f32() * (e + 1) as f32)
                .collect();
            ensure!(actual[row * experts..(row + 1) * experts] == expected);
            let mut ids: Vec<_> = (0..experts).collect();
            ids.sort_by(|&a, &b| expected[b].total_cmp(&expected[a]));
            ensure!(expected[ids[2]] > expected[ids[3]]);
            let mut picked = chosen[3 * row..3 * row + 3].to_vec();
            picked.sort_unstable();
            let mut top = ids[..3].to_vec();
            top.sort_unstable();
            ensure!(picked.iter().map(|&id| id as usize).eq(top));
        }
    }
    Ok(())
}
