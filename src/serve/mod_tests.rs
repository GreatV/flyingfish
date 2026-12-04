use super::*;

#[test]
fn slot_rejects_second_admission_then_recovers() {
    let mut slot = Slot::Idle;
    slot.admit().expect("first admission");
    let error = slot.admit().expect_err("second admission must fail");
    assert!(error.to_string().contains("busy"));
    slot = Slot::Idle;
    slot.admit().expect("admission after idle");
}
#[test]
fn unavailable_engine_never_admits_a_new_request() {
    let mut slot = Slot::Unavailable;
    assert!(
        slot.admit()
            .expect_err("failed recovery stays unavailable")
            .to_string()
            .contains("unavailable")
    );
    assert_eq!(slot, Slot::Unavailable);
}

#[test]
fn engine_panic_marks_slot_unavailable_and_exposes_failure() {
    let slot = Mutex::new(Slot::Running);
    let (events, mut receiver) = tokio_mpsc::channel(1);
    assert!(!run_request(&slot, &events, || panic!(
        "injected engine panic"
    )));
    assert_eq!(*slot.lock().unwrap(), Slot::Unavailable);
    assert!(matches!(receiver.try_recv(), Ok(EngineEvent::Failed(_))));
    assert!(slot.lock().unwrap().admit().is_err());
    drop(receiver);
    assert!(!run_request(&slot, &events, || panic!(
        "disconnected client"
    )));
    assert_eq!(*slot.lock().unwrap(), Slot::Unavailable);
}

#[test]
fn engine_panic_delivers_failed_event_when_event_channel_is_full() {
    let slot = Arc::new(Mutex::new(Slot::Running));
    let (events, mut receiver) = tokio_mpsc::channel(1);
    events.try_send(EngineEvent::Token(7)).expect("fill slot");
    let worker_slot = slot.clone();
    let worker = thread::spawn(move || {
        assert!(!run_request(&worker_slot, &events, || {
            panic!("full channel panic")
        }));
    });
    assert!(matches!(
        receiver.blocking_recv(),
        Some(EngineEvent::Token(7))
    ));
    let terminal = receiver.blocking_recv();
    assert!(
        matches!(terminal, Some(EngineEvent::Failed(ref msg)) if msg.contains("full channel panic")),
        "expected Failed event after draining full channel"
    );
    worker.join().expect("worker join");
    assert_eq!(*slot.lock().unwrap(), Slot::Unavailable);
}

#[test]
fn slot_is_idle_before_done_event_is_observable() {
    let slot = Arc::new(Mutex::new(Slot::Running));
    let (events, mut receiver) = tokio_mpsc::channel(1);
    let worker_slot = slot.clone();
    let worker = thread::spawn(move || {
        assert!(run_request(&worker_slot, &events, || Ok(
            EngineEvent::Done {
                ids: vec![42],
                rounds: 1,
                length_reached: false,
            }
        )));
    });
    assert!(matches!(
        receiver.blocking_recv(),
        Some(EngineEvent::Done { .. })
    ));
    assert_eq!(*slot.lock().unwrap(), Slot::Idle);
    worker.join().expect("worker join");
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "loads the official DeepSeek-V4.1-Flash; set F3_MODEL and FLYINGFISH_RUNTIME_DIR"]
fn deepseek_plain_serving_decodes_past_the_first_token() -> Result<()> {
    let model_dir = PathBuf::from(std::env::var_os("F3_MODEL").context("F3_MODEL missing")?);
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
    );
    let settings = crate::backend::Settings {
        tree_builder: crate::backend::TreeBuilder::Waves,
        spec_budget: crate::backend::SpecBudget::Chain,
        spec_graph: false,
        draft_model: None,
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::kv::KvFormat::Bf16,
        runtime_dir: Some(runtime),
    };
    let options = SpecOptions {
        device: 0,
        capacity: 64,
        chunk: None,
        backend: settings.clone(),
        count: 4,
        ignore_eos: true,
    };
    let mut model = Model::load(&model_dir, 0, 64, None, settings)?;
    ensure!(
        model.graph_decode(),
        "DeepSeek-V4.1 graph decode is not bound"
    );
    for request in 0..2 {
        let mut seen = 0;
        let output =
            produce_plain_events(&mut model, &[785, 10567, 1087], None, &options, &mut |_| {
                seen += 1;
                true
            })?;
        ensure!(
            seen == 4 && output.ids.len() == 4,
            "request {request} produced {seen} events and {} ids",
            output.ids.len()
        );
    }
    let mut trace = crate::trace::Trace::default();
    let traced = crate::model::generate_plain(
        &mut model,
        &[785, 10567, 1087],
        2,
        true,
        false,
        Some(&mut trace),
        &mut |_| true,
    );
    ensure!(
        traced.is_err_and(|error| error.to_string().contains("record no trace tensors")),
        "DeepSeek-V4.1 accepted a trace target it does not record"
    );
    println!(
        "PASS deepseek_plain_serving requests=2 tokens=4 graph_decode=true trace_rejected=true"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "loads official GLM-5.3-Flash; set FF_GLM_MODEL and FLYINGFISH_RUNTIME_DIR"]
fn glm_plain_serving_decodes_past_the_first_token() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window required"
    );
    let model_dir =
        PathBuf::from(std::env::var_os("FF_GLM_MODEL").context("FF_GLM_MODEL missing")?);
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
    );
    let settings = crate::backend::Settings {
        tree_builder: crate::backend::TreeBuilder::Waves,
        spec_budget: crate::backend::SpecBudget::Chain,
        spec_graph: false,
        draft_model: None,
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::kv::KvFormat::Bf16,
        runtime_dir: Some(runtime),
    };
    let options = SpecOptions {
        device: 0,
        capacity: 64,
        chunk: None,
        backend: settings.clone(),
        count: 4,
        ignore_eos: true,
    };
    let mut model = Model::load(&model_dir, 0, 64, None, settings)?;
    ensure!(
        model.graph_decode() == cfg!(feature = "cuda"),
        "GLM-5.3 graph capability differs from backend binding"
    );
    let prompt = [785, 10567, 1087];
    let mut eager_ids = Vec::with_capacity(4);
    model.reset()?;
    let first = model.prefill(&prompt, None)?;
    eager_ids.push(first);
    for _ in 0..3 {
        let next = model.decode(false, None)?;
        eager_ids.push(next);
    }
    ensure!(eager_ids.len() == 4, "expected 4 eager greedy tokens");
    for request in 0..2 {
        let output = produce_plain_events(&mut model, &prompt, None, &options, &mut |_| true)?;
        ensure!(
            output.ids == eager_ids,
            "request {request} serving ids {:?} differ from eager greedy ids {:?}",
            output.ids,
            eager_ids
        );
    }
    println!(
        "PASS glm_plain_serving requests=2 tokens=4 graph_decode={} ids_match_eager=true",
        model.graph_decode()
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "loads official GLM-5.3-Flash MTP; set FF_GLM_MODEL and FLYINGFISH_RUNTIME_DIR"]
fn glm_mtp_serving_decodes_and_matches_mtp_engine() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window required"
    );
    let model_dir =
        PathBuf::from(std::env::var_os("FF_GLM_MODEL").context("FF_GLM_MODEL missing")?);
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
    );
    let settings = crate::backend::Settings {
        tree_builder: crate::backend::TreeBuilder::Waves,
        spec_budget: crate::backend::SpecBudget::Chain,
        spec_graph: false,
        draft_model: None,
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::kv::KvFormat::Bf16,
        runtime_dir: Some(runtime),
    };
    let options = SpecOptions {
        device: 0,
        capacity: 64,
        chunk: None,
        backend: settings.clone(),
        count: 4,
        ignore_eos: true,
    };
    let mut model = Model::load_mtp(&model_dir, &options, 1, false)?;
    let prompt = [785, 10567, 1087];
    // 2026-11-07: G-MTP5 gates serving MTP ids against engine MTP path ids; 1-row eager ids are informational.
    let mut eager_greedy_ids = Vec::with_capacity(4);
    model.reset()?;
    let first = model.prefill(&prompt, None)?;
    eager_greedy_ids.push(first);
    for _ in 0..3 {
        let next = model.decode(false, None)?;
        eager_greedy_ids.push(next);
    }
    ensure!(
        eager_greedy_ids.len() == 4,
        "expected 4 eager greedy tokens"
    );
    model.reset_mtp()?;
    let engine_mtp = model.generate_mtp_reuse(&prompt, &options, false, &mut |_, _| true)?;
    ensure!(
        engine_mtp.ids.len() == 4,
        "expected 4 engine MTP tokens, got {:?}",
        engine_mtp.ids
    );
    for request in 0..2 {
        let mut mtp_rounds = 0;
        let mut streamed_ids = Vec::with_capacity(4);
        let output = produce_mtp_events(
            &mut model,
            &prompt,
            &options,
            &mut |event| {
                if let EngineEvent::Tokens { ids, .. } = event {
                    streamed_ids.extend_from_slice(&ids);
                }
                true
            },
            &mut mtp_rounds,
        )?;
        ensure!(
            output.ids == engine_mtp.ids && streamed_ids == engine_mtp.ids,
            "request {request} serving MTP ids {:?} (streamed {:?}) differ from engine MTP ids {:?}",
            output.ids,
            streamed_ids,
            engine_mtp.ids
        );
    }
    println!(
        "PASS glm_mtp_serving requests=2 tokens=4 ids_match_mtp_engine=true ids={:?} eager_greedy_ids={:?}",
        engine_mtp.ids, eager_greedy_ids
    );
    Ok(())
}
