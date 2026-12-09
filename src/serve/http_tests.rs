use super::*;
use crate::backend::{Settings, SpecBudget, TreeBuilder};
use crate::serve::{EngineCommand, Slot};
use anyhow::ensure;
use std::sync::{Mutex, mpsc};
use std::time::Duration;

fn state(
    shared: Shared,
    template: String,
    bos_token: String,
    capacity: usize,
    slot: Slot,
) -> (Arc<AppState>, mpsc::Receiver<EngineCommand>) {
    let (commands, receiver) = mpsc::channel();
    let mut env = Environment::new();
    env.set_unknown_method_callback(template_string_methods);
    env.add_function("raise_exception", template_exception);
    env.add_template_owned("chat", template).expect("template");
    let backend = Backend {
        commands,
        slot: Arc::new(Mutex::new(slot)),
        vocab_size: 300_000,
        draft_config: None,
        mtp: false,
        options: crate::spec::Options {
            device: 0,
            capacity,
            chunk: None,
            backend: Settings {
                tree_builder: TreeBuilder::Waves,
                spec_budget: SpecBudget::Chain,
                spec_graph: true,
                draft_model: None,
                runtime_dir: None,
                prefix_cache: false,
                device_budget_gib: None,
                kv_format: crate::kv::KvFormat::Bf16,
            },
            count: 256,
            ignore_eos: false,
        },
    };
    (
        Arc::new(AppState {
            backend,
            shared,
            env,
            model_name: "test".into(),
            bos_token,
            request_counter: AtomicU64::new(0),
            image_processor: None,
        }),
        receiver,
    )
}

fn test_state(capacity: usize, slot: Slot) -> (Arc<AppState>, mpsc::Receiver<EngineCommand>) {
    let model = tokenizers::models::wordlevel::WordLevel::builder()
        .vocab([("[UNK]".into(), 0), ("a".into(), 1)].into_iter().collect())
        .unk_token("[UNK]".into())
        .build()
        .expect("word-level model");
    state(
        Shared::new(tokenizers::Tokenizer::new(model)),
        "{{ messages[0].content }}".into(),
        String::new(),
        capacity,
        slot,
    )
}

async fn body_json(response: Response) -> serde_json::Value {
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .expect("response bytes");
    serde_json::from_slice(&bytes).expect("JSON response")
}

#[tokio::test]
async fn oversized_prompt_is_rejected_before_admission() {
    let (state, commands) = test_state(2, Slot::Idle);
    let request =
        serde_json::from_value(json!({"prompt": [1, 1], "max_tokens": 1})).expect("request");
    let response = completions(State(state.clone()), Json(request)).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = body_json(response).await;
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("KV capacity 3")
    );
    assert!(commands.try_recv().is_err());
    assert_eq!(*state.backend.slot.lock().unwrap(), Slot::Idle);
}

#[tokio::test]
async fn concurrent_request_gets_documented_busy_response() {
    let (state, commands) = test_state(16, Slot::Running);
    let request = serde_json::from_value(json!({"prompt": [1], "max_tokens": 1})).expect("request");
    let response = completions(State(state), Json(request)).await;
    assert_eq!(response.status(), StatusCode::CONFLICT);
    assert_eq!(body_json(response).await["error"]["type"], "server_busy");
    assert!(commands.try_recv().is_err());
}

#[tokio::test]
async fn dropping_stream_closes_engine_event_receiver() {
    let (state, commands) = test_state(16, Slot::Idle);
    let request = serde_json::from_value(json!({"prompt": [1], "max_tokens": 8, "stream": true}))
        .expect("request");
    let response = completions(State(state), Json(request)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let EngineCommand { events, .. } = commands.try_recv().expect("generate");
    assert!(!events.is_closed());
    drop(response);
    assert!(events.is_closed());
    assert!(
        events
            .send(EngineEvent::Tokens {
                ids: vec![1],
                accepted: 0
            })
            .await
            .is_err()
    );
}

#[tokio::test]
async fn unread_stream_never_blocks_the_engine_for_a_full_request() {
    let (state, commands) = test_state(128, Slot::Idle);
    let request = serde_json::from_value(json!({"prompt": [1], "max_tokens": 100, "stream": true}))
        .expect("request");
    let response = completions(State(state), Json(request)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let EngineCommand { events, .. } = commands.try_recv().expect("generate");
    let (finished, done) = mpsc::channel();
    let engine = std::thread::spawn(move || {
        for id in 0..100 {
            events
                .blocking_send(EngineEvent::Tokens {
                    ids: vec![id],
                    accepted: 0,
                })
                .expect("token event");
        }
        events
            .blocking_send(EngineEvent::Done {
                ids: (0..100).collect(),
                rounds: 0,
                length_reached: true,
            })
            .expect("terminal event");
        finished.send(()).expect("finished");
    });
    done.recv_timeout(Duration::from_secs(5))
        .expect("engine blocked on an unread stream");
    engine.join().expect("engine thread");
    drop(response);
}

#[tokio::test]
async fn stream_detokenizer_error_emits_error_and_stops() -> Result<()> {
    let (state, _commands) = test_state(16, Slot::Idle);
    let bad_id = 299_999u32;
    ensure!(
        state
            .shared
            .detok()
            .push(std::slice::from_ref(&bad_id))
            .is_err(),
        "out-of-vocabulary fixture must fail detokenization"
    );
    let (events, receiver) = tokio_mpsc::channel(1);
    events
        .send(EngineEvent::Tokens {
            ids: vec![bad_id],
            accepted: 0,
        })
        .await?;
    let response = respond(receiver, state, "test".into(), false, true, 1).await;
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await?;
    let text = std::str::from_utf8(&bytes)?;
    assert!(!text.contains("data: [DONE]"), "{text}");
    let payload = text
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(serde_json::from_str::<serde_json::Value>)
        .collect::<Result<Vec<_>, _>>()?;
    ensure!(payload.len() == 1, "{payload:?}");
    ensure!(
        payload[0]["error"]["message"]
            .as_str()
            .is_some_and(|message| message.starts_with("detokenize failed")),
        "{payload:?}"
    );
    Ok(())
}

#[tokio::test]
async fn completion_respects_exact_plain_capacity_and_counts() {
    let (state, commands) = test_state(2, Slot::Idle);
    let worker = std::thread::spawn(move || {
        let EngineCommand { request, events } =
            commands.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(request.ids, [1]);
        assert_eq!(request.max_new_tokens, 1);
        events
            .blocking_send(EngineEvent::Tokens {
                ids: vec![1],
                accepted: 0,
            })
            .unwrap();
        events
            .blocking_send(EngineEvent::Done {
                ids: vec![1],
                rounds: 0,
                length_reached: true,
            })
            .unwrap();
    });
    let request = serde_json::from_value(json!({"prompt": [1], "max_tokens": 1})).unwrap();
    let response = completions(State(state), Json(request)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = body_json(response).await;
    assert_eq!(body["choices"][0]["text"], "a");
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    assert_eq!(
        body["usage"],
        json!({"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})
    );
    worker.join().unwrap();
}

fn image_processor(tag: &str) -> Result<super::super::image::Processor> {
    let dir = std::env::temp_dir().join(format!("ff-image-header-{tag}-{}", std::process::id()));
    std::fs::create_dir(&dir)?;
    std::fs::write(
        dir.join("config.json"),
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/q38-config.json"
        )),
    )?;
    std::fs::write(
        dir.join("preprocessor_config.json"),
        serde_json::to_vec(&json!({
            "size":{"shortest_edge":65536,"longest_edge":16777216},
            "patch_size":16,"temporal_patch_size":2,"merge_size":2,
            "image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]
        }))?,
    )?;
    let processor = super::super::image::Processor::load(&dir, None)?.context("processor")?;
    std::fs::remove_dir_all(dir)?;
    Ok(processor)
}

fn image_request_state(
    slot: Slot,
    tag: &str,
) -> Result<(Arc<AppState>, mpsc::Receiver<EngineCommand>)> {
    let model = tokenizers::models::wordlevel::WordLevel::builder()
        .vocab(
            [("[UNK]".into(), 0), ("<|image_pad|>".into(), 248056)]
                .into_iter()
                .collect(),
        )
        .unk_token("[UNK]".into())
        .build()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let (mut state, commands) = state(
        Shared::new(tokenizers::Tokenizer::new(model)),
        "<|image_pad|>".into(),
        String::new(),
        256,
        slot,
    );
    Arc::get_mut(&mut state).unwrap().image_processor = Some(image_processor(tag)?);
    Ok((state, commands))
}

fn pixel_fixture(animated: bool) -> Result<String> {
    let mut png = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png, 1, 1);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        if animated {
            encoder.set_animated(2, 0)?;
        }
        let mut writer = encoder.write_header()?;
        writer.write_image_data(&[1, 2, 3])?;
        if animated {
            writer.write_image_data(&[3, 2, 1])?;
        }
    }
    // Header stays readable, but no frame can be decoded.
    let idat = png
        .windows(4)
        .position(|bytes| bytes == b"IDAT")
        .context("IDAT")?;
    png.truncate(idat + 4);
    Ok(format!("data:image/png;base64,{}", base64::encode(png)))
}

async fn image_response(state: Arc<AppState>, url: &str) -> Response {
    let request = serde_json::from_value(json!({"messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":url}}
        ]}],"max_tokens":1}))
    .unwrap();
    chat_completions(State(state), Json(request)).await
}

#[test]
fn admission_guard_releases_on_drop_and_engine_disconnect() -> Result<()> {
    let (state, commands) = test_state(256, Slot::Idle);
    let admission = state.backend.reserve()?;
    assert!(state.backend.reserve().is_err());
    drop(admission);
    assert_eq!(*state.backend.slot.lock().unwrap(), Slot::Idle);
    let admission = state.backend.reserve()?;
    *state.backend.slot.lock().unwrap() = Slot::Unavailable;
    drop(admission);
    assert_eq!(*state.backend.slot.lock().unwrap(), Slot::Unavailable);
    assert!(state.backend.reserve().is_err());
    *state.backend.slot.lock().unwrap() = Slot::Idle;
    let admission = state.backend.reserve()?;
    drop(commands);
    let (events, _receiver) = tokio_mpsc::channel(1);
    assert!(
        admission
            .send(
                Request {
                    ids: vec![1],
                    max_new_tokens: 1,
                    images: None
                },
                events
            )
            .is_err()
    );
    assert_eq!(*state.backend.slot.lock().unwrap(), Slot::Unavailable);
    Ok(())
}

#[tokio::test]
async fn busy_image_request_rejects_before_pixel_decode() -> Result<()> {
    let (state, commands) = image_request_state(Slot::Running, "busy")?;
    let url = pixel_fixture(false)?;
    let processor = state.image_processor.as_ref().unwrap();
    let planned = processor.plan_url(&url)?;
    assert_eq!(processor.image_tokens(&planned, 0)?, 64);
    assert!(processor.prepare_url(&url).is_err());
    let response = image_response(state.clone(), &url).await;
    assert_eq!(response.status(), StatusCode::CONFLICT);
    assert!(commands.try_recv().is_err());
    assert_eq!(*state.backend.slot.lock().unwrap(), Slot::Running);
    Ok(())
}

#[tokio::test]
async fn busy_video_rejects_before_probe_and_probe_error_releases_admission() -> Result<()> {
    let calls = &super::super::image::VIDEO_PROBE_TRAP_CALLS;
    calls.store(0, Ordering::Relaxed);
    let url = format!(
        "data:video/mp4;base64,{}",
        base64::encode(b"flyingfish-admission-probe-trap")
    );
    for (slot, expected_calls, status) in [
        (Slot::Running, 0, StatusCode::CONFLICT),
        (Slot::Idle, 1, StatusCode::BAD_REQUEST),
    ] {
        let (state, commands) = image_request_state(slot, "probe-admission")?;
        let request = serde_json::from_value(json!({"messages":[{"role":"user","content":[
                {"type":"video_url","video_url":{"url":url}}
            ]}],"max_tokens":1}))?;
        let response = chat_completions(State(state.clone()), Json(request)).await;
        assert_eq!(response.status(), status);
        assert_eq!(calls.load(Ordering::Relaxed), expected_calls);
        assert!(commands.try_recv().is_err());
        if expected_calls == 1 {
            assert_eq!(*state.backend.slot.lock().unwrap(), Slot::Idle);
            drop(state.backend.reserve()?);
        }
    }
    Ok(())
}

#[tokio::test]
async fn blocking_media_keeps_admission_until_cancelled_work_finishes() -> Result<()> {
    let (state, _commands) = test_state(256, Slot::Idle);
    let admission = state.backend.reserve()?;
    let runtime_thread = std::thread::current().id();
    let (started, waiting) = tokio::sync::oneshot::channel();
    let (release, blocked) = mpsc::sync_channel(1);
    let request = tokio::spawn(with_admission(admission, move || {
        assert_ne!(std::thread::current().id(), runtime_thread);
        started.send(()).unwrap();
        blocked.recv_timeout(Duration::from_secs(5)).unwrap();
    }));
    tokio::time::timeout(Duration::from_secs(2), waiting).await??;
    let advanced = tokio::spawn(async { 7 }).await?;
    assert_eq!(advanced, 7);
    request.abort();
    assert!(matches!(request.await, Err(error) if error.is_cancelled()));
    assert_eq!(*state.backend.slot.lock().unwrap(), Slot::Running);
    assert!(state.backend.reserve().is_err());
    release.send(())?;
    tokio::time::timeout(Duration::from_secs(2), async {
        while *state.backend.slot.lock().unwrap() != Slot::Idle {
            tokio::task::yield_now().await;
        }
    })
    .await?;
    let admission = state.backend.reserve()?;
    let (result, admission) = with_admission(admission, || -> Result<()> {
        anyhow::bail!("injected preprocessing error")
    })
    .await?;
    assert!(result.is_err());
    drop(admission);
    assert_eq!(*state.backend.slot.lock().unwrap(), Slot::Idle);
    Ok(())
}

#[tokio::test]
async fn image_decode_failure_releases_admission() -> Result<()> {
    let (state, commands) = image_request_state(Slot::Idle, "decode-error")?;
    let response = image_response(state.clone(), &pixel_fixture(false)?).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let message = body_json(response).await["error"]["message"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(message.contains("image input:"), "{message}");
    assert!(commands.try_recv().is_err());
    assert_eq!(*state.backend.slot.lock().unwrap(), Slot::Idle);
    // A second reservation proves the failed request did not retain ownership.
    drop(state.backend.reserve()?);
    Ok(())
}

#[tokio::test]
async fn animated_png_rejects_before_frame_decode() -> Result<()> {
    let (state, commands) = image_request_state(Slot::Idle, "apng")?;
    let url = pixel_fixture(true)?;
    let error = super::super::image::load_image(&url)
        .err()
        .context("APNG decoded")?;
    assert_eq!(error.to_string(), "animated PNG not supported");
    let response = image_response(state.clone(), &url).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(
        body_json(response).await["error"]["message"]
            .as_str()
            .unwrap()
            .contains("animated PNG not supported")
    );
    assert!(commands.try_recv().is_err());
    assert_eq!(*state.backend.slot.lock().unwrap(), Slot::Idle);
    Ok(())
}

#[tokio::test]
async fn multi_image_budget_rejects_before_any_pixel_decode() -> Result<()> {
    let processor = image_processor("budget")?;
    let mut png = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png, 1, 1);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.write_header()?.write_image_data(&[1, 2, 3])?;
    }
    let idat = png
        .windows(4)
        .position(|bytes| bytes == b"IDAT")
        .context("IDAT")?;
    png.truncate(idat + 4);
    let url = format!("data:image/png;base64,{}", base64::encode(png));
    let planned = processor.plan_url(&url)?;
    assert_eq!(processor.image_tokens(&planned, 0)?, 64);
    assert!(
        processor.prepare_url(&url).is_err(),
        "fixture must reject pixel decoding"
    );
    let (mut state, commands) = test_state(64, Slot::Idle);
    Arc::get_mut(&mut state).unwrap().image_processor = Some(processor);
    let request = serde_json::from_value(json!({
        "messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":url}},
            {"type":"image_url","image_url":{"url":url}}
        ]}],"max_tokens":1
    }))?;
    let response = chat_completions(State(state.clone()), Json(request)).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(
        body_json(response).await["error"]["message"]
            .as_str()
            .unwrap()
            .contains("image tokens exceed request capacity before pixel preprocessing")
    );
    assert!(commands.try_recv().is_err());
    assert_eq!(*state.backend.slot.lock().unwrap(), Slot::Idle);
    Ok(())
}

#[tokio::test]
async fn malformed_content_parts_are_rejected_before_admission() {
    for content in [
        json!([{"type":"text","text":2}]),
        json!([{"type":"video_url","video_url":{"url":"file:///a"}}]),
        json!([{"type":"image_url","image_url":{"url":"file:///a"}}]),
    ] {
        let (state, commands) = test_state(256, Slot::Idle);
        let request = serde_json::from_value(json!({
            "messages":[{"role":"user","content":content}], "max_tokens":1
        }))
        .unwrap();
        let response = chat_completions(State(state.clone()), Json(request)).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(commands.try_recv().is_err());
        assert_eq!(*state.backend.slot.lock().unwrap(), Slot::Idle);
    }
}

#[tokio::test]
async fn video_parts_name_unsupported_processor_options() {
    for (part, needle) in [
        (
            json!({"type":"video_url","video_url":{"url":"/nonexistent.mp4","stack_frames":2}}),
            "stack_frames 2 is not supported",
        ),
        (
            json!({"type":"video_url","video_url":{"url":"/nonexistent.mp4","downsample_mode":"4x"}}),
            "downsample_mode \"4x\" is not supported",
        ),
    ] {
        let (state, commands) = test_state(256, Slot::Idle);
        let request = serde_json::from_value(json!({
            "messages":[{"role":"user","content":[part]}], "max_tokens":1
        }))
        .unwrap();
        let response = chat_completions(State(state.clone()), Json(request)).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = body_json(response).await;
        let message = body["error"]["message"].as_str().unwrap();
        assert!(message.contains(needle), "{needle}: {message}");
        assert!(commands.try_recv().is_err());
        assert_eq!(*state.backend.slot.lock().unwrap(), Slot::Idle);
    }
}

#[tokio::test]
#[ignore = "requires FF_IMAGE_CHAT_REFERENCE generated by the HF processor"]
async fn image_chat_matches_hf_ids_and_grids() -> Result<()> {
    let reference = std::env::var("FF_IMAGE_CHAT_REFERENCE")?;
    let reference: serde_json::Value = serde_json::from_reader(std::fs::File::open(reference)?)?;
    let model = std::path::Path::new(reference["model"].as_str().context("model path")?);
    for (index, case) in reference["cases"]
        .as_array()
        .context("cases")?
        .iter()
        .enumerate()
    {
        let expected: Vec<u32> = serde_json::from_value(case["input_ids"].clone())?;
        let mut content = Vec::new();
        for file in case["files"].as_array().context("image files")? {
            let file = file.as_str().context("image file")?;
            let bytes = std::fs::read(file)?;
            let url = format!("data:image/png;base64,{}", base64::encode(bytes));
            content.push(json!({"type":"image_url","image_url":{"url":url}}));
        }
        content.push(json!({"type":"text","text":case["prompt"]}));
        let (mut state, commands) = state(
            Shared::load(model)?,
            read_chat_template(model)?,
            read_bos_token(model)?,
            expected.len() + 1,
            Slot::Idle,
        );
        Arc::get_mut(&mut state).unwrap().image_processor =
            super::super::image::Processor::load(model, None)?;
        if index == 0 {
            let rejected = serde_json::from_value(json!({
                "messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"file:///etc/passwd"}}]}],
                "max_tokens":1
            }))?;
            let response = chat_completions(State(state.clone()), Json(rejected)).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(
                body_json(response).await["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("base64 data URL")
            );
            assert!(commands.try_recv().is_err());
            assert_eq!(*state.backend.slot.lock().unwrap(), Slot::Idle);
        }
        let request = serde_json::from_value(json!({
            "messages":[{"role":"user","content":content}], "max_tokens":1,
            "chat_template_kwargs":{"enable_thinking":false}, "stream":true
        }))?;
        let response = chat_completions(State(state), Json(request)).await;
        assert_eq!(response.status(), StatusCode::OK, "{}", case["name"]);
        let EngineCommand { request, events } = commands.try_recv()?;
        assert_eq!(request.ids, expected, "{} chat IDs", case["name"]);
        let prepared = request.images.context("image payload")?;
        let grids: Vec<_> = prepared.grids.iter().map(|g| [g.t, g.h, g.w]).collect();
        assert_eq!(
            serde_json::to_value(&grids)?,
            case["grids"],
            "{} grids",
            case["name"]
        );
        let features: usize = prepared
            .grids
            .iter()
            .map(|g| g.feature_rows(2).unwrap())
            .sum();
        assert_eq!(
            prepared.modality_ids.iter().filter(|&&v| v == 1).count(),
            features
        );
        assert_eq!(prepared.pixel_values.len(), features * 4 * 1536);
        let processor = super::super::image::Processor::load(model, None)?.context("processor")?;
        let mut direct_pixels = Vec::new();
        for file in case["files"].as_array().unwrap() {
            let image =
                super::super::image::decode_image(&std::fs::read(file.as_str().unwrap())?, None)?;
            direct_pixels.extend(processor.prepare_rgb(&image)?.pixel_values);
        }
        assert!(
            prepared
                .pixel_values
                .iter()
                .map(|v| v.to_bits())
                .eq(direct_pixels.iter().map(|v| v.to_bits())),
            "HTTP pixels differ from direct Rust preprocessing"
        );
        let path = std::env::temp_dir().join(format!(
            "flyingfish-image-roundtrip-{}-{index}.safetensors",
            std::process::id()
        ));
        let spec = crate::model_spec::ModelSpec::read(model)?;
        prepared.save(&spec, &request.ids, &path)?;
        let replay = super::super::image::PreparedInput::read(&spec, &path, &request.ids)?;
        assert!(super::super::image::PreparedInput::read(&spec, &path, &[0]).is_err());
        std::fs::remove_file(&path)?;
        assert_eq!(replay.grids, prepared.grids);
        assert_eq!(replay.modality_ids, prepared.modality_ids);
        assert!(
            replay
                .pixel_values
                .iter()
                .map(|v| v.to_bits())
                .eq(prepared.pixel_values.iter().map(|v| v.to_bits())),
            "input trace changed pixel bits"
        );
        events
            .send(EngineEvent::Done {
                ids: vec![],
                rounds: 0,
                length_reached: true,
            })
            .await?;
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await?;
        assert!(std::str::from_utf8(&bytes)?.contains("data: [DONE]"));
        println!(
            "{}: {} IDs, {} images exact",
            case["name"],
            expected.len(),
            grids.len()
        );
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires FF_CHAT_REFERENCE generated by the HF processor and its local model files"]
async fn qwen_chat_matches_hf_processor_and_serves_both_response_modes() -> Result<()> {
    let reference = std::env::var("FF_CHAT_REFERENCE").context("FF_CHAT_REFERENCE")?;
    let reference: serde_json::Value = serde_json::from_reader(std::fs::File::open(reference)?)?;
    let model = std::path::Path::new(reference["model"].as_str().context("model path")?);
    let cases = reference["cases"].as_array().context("cases")?;
    ensure!(!cases.is_empty(), "reference must contain cases");
    for (index, case) in cases.iter().enumerate() {
        let shared = Shared::load(model)?;
        let output = shared.encode_chat("4")?;
        let expected: Vec<u32> = serde_json::from_value(case["input_ids"].clone())?;
        let (state, commands) = state(
            shared,
            read_chat_template(model)?,
            read_bos_token(model)?,
            4096,
            Slot::Idle,
        );
        let messages = serde_json::from_value::<Vec<serde_json::Value>>(case["messages"].clone())?;
        let options = serde_json::from_value(case["kwargs"].clone())?;
        let rendered = render_chat(&state.env, &messages, &state.bos_token, &options)?;
        assert_eq!(
            rendered,
            case["rendered"].as_str().unwrap(),
            "{} text",
            case["name"]
        );
        assert_eq!(
            state.shared.encode_chat(&rendered)?,
            expected,
            "{} ids",
            case["name"]
        );
        let worker = std::thread::spawn(move || {
            let EngineCommand { request, events } =
                commands.recv_timeout(Duration::from_secs(5)).unwrap();
            events
                .blocking_send(EngineEvent::Tokens {
                    ids: output.clone(),
                    accepted: 0,
                })
                .unwrap();
            events
                .blocking_send(EngineEvent::Done {
                    ids: output,
                    rounds: 0,
                    length_reached: true,
                })
                .unwrap();
            request.ids
        });
        let stream = index % 2 == 0;
        let request = serde_json::from_value(json!({
            "messages": case["messages"], "chat_template_kwargs": case["kwargs"],
            "temperature": 0, "max_tokens": 1, "stream": stream,
        }))?;
        let response = chat_completions(State(state), Json(request)).await;
        assert_eq!(response.status(), StatusCode::OK, "{}", case["name"]);
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await?;
        if stream {
            let text = std::str::from_utf8(&bytes)?;
            assert!(text.contains("data: [DONE]"));
            let mut generated = String::new();
            for line in text.lines().filter_map(|line| line.strip_prefix("data: ")) {
                if line == "[DONE]" {
                    continue;
                }
                let chunk: serde_json::Value = serde_json::from_str(line)?;
                if let Some(content) = chunk["choices"][0]["delta"]["content"].as_str() {
                    generated.push_str(content);
                }
            }
            assert_eq!(generated, "4");
        } else {
            let body: serde_json::Value = serde_json::from_slice(&bytes)?;
            assert_eq!(body["choices"][0]["message"]["content"], "4");
            assert_eq!(body["usage"]["prompt_tokens"], expected.len());
        }
        assert_eq!(
            worker.join().expect("mock worker"),
            expected,
            "{} HTTP ids",
            case["name"]
        );
    }
    Ok(())
}

#[tokio::test]
async fn stream_abort_flushes_pending_detok_suffix_and_non_stream_matches() -> Result<()> {
    let mut alphabet = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .collect::<Vec<_>>();
    alphabet.sort_unstable();
    let vocab: tokenizers::models::bpe::Vocab = alphabet
        .into_iter()
        .enumerate()
        .map(|(id, ch)| (ch.to_string(), id as u32))
        .chain([("[UNK]".into(), 256)])
        .collect();
    let model = tokenizers::models::bpe::BPE::builder()
        .vocab_and_merges(vocab, Vec::new())
        .unk_token("[UNK]".into())
        .build()
        .map_err(|e| anyhow::anyhow!("bpe: {e}"))?;
    let mut tok = tokenizers::Tokenizer::new(model);
    tok.with_pre_tokenizer(Some(
        tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, false, false),
    ));
    tok.with_decoder(Some(
        tokenizers::pre_tokenizers::byte_level::ByteLevel::default(),
    ));
    let shared = Shared::new(tok);
    let lead = shared.token_id("Ã")?;
    let (st, _cmds) = state(shared, String::new(), String::new(), 64, Slot::Idle);
    let (tx, rx) = tokio_mpsc::channel(4);
    tx.send(EngineEvent::Token(lead)).await?;
    tx.send(EngineEvent::Aborted { ids: vec![lead] }).await?;
    let response = respond(rx, st.clone(), "abort-1".into(), true, true, 1).await;
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await?;
    let body = std::str::from_utf8(&bytes)?;
    let chunks: Vec<serde_json::Value> = body
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|&line| line != "[DONE]")
        .map(serde_json::from_str)
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(chunks.len(), 3, "{chunks:?}");
    let created = chunks[0]["created"].as_u64().context("created")?;
    assert!(
        chunks
            .iter()
            .all(|c| c["created"].as_u64() == Some(created))
    );
    assert_eq!(chunks[2]["choices"][0]["delta"]["content"], "\u{FFFD}");
    assert_eq!(chunks[2]["choices"][0]["finish_reason"], "aborted");

    // Non-streaming handles EngineEvent::Token and out-of-vocab error cleanly.
    let (tx2, rx2) = tokio_mpsc::channel(4);
    let a_id = st.shared.token_id("a")?;
    tx2.send(EngineEvent::Token(a_id)).await?;
    tx2.send(EngineEvent::Done {
        ids: vec![a_id],
        rounds: 1,
        length_reached: false,
    })
    .await?;
    let resp2 = respond(rx2, st.clone(), "ns-1".into(), false, false, 1).await;
    assert_eq!(resp2.status(), StatusCode::OK);
    let j2 = body_json(resp2).await;
    assert_eq!(j2["choices"][0]["text"], "a");
    assert_eq!(j2["usage"]["completion_tokens"], 1);

    let (tx3, rx3) = tokio_mpsc::channel(4);
    tx3.send(EngineEvent::Token(299_999)).await?;
    tx3.send(EngineEvent::Done {
        ids: vec![299_999],
        rounds: 1,
        length_reached: false,
    })
    .await?;
    let resp3 = respond(rx3, st, "ns-err".into(), false, false, 1).await;
    assert_eq!(resp3.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let j3 = body_json(resp3).await;
    assert!(
        j3["error"]["message"]
            .as_str()
            .is_some_and(|m| m.starts_with("detokenize failed"))
    );
    Ok(())
}

#[tokio::test]
async fn mismatched_max_tokens_with_media_rejects_before_slot_reservation() -> Result<()> {
    let (state, commands) = test_state(64, Slot::Running);
    let request = serde_json::from_value(json!({
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        ]}],
        "max_tokens": 1,
        "max_completion_tokens": 2
    }))?;
    let response = chat_completions(State(state), Json(request)).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(commands.try_recv().is_err());
    Ok(())
}

fn render_template_expr(source: &str) -> Result<String, minijinja::Error> {
    let mut env = Environment::new();
    env.set_unknown_method_callback(template_string_methods);
    env.render_str(source, ())
}

#[test]
fn template_replace_requires_two_string_arguments() {
    for source in ["{{ 'a-b'.replace('-') }}", "{{ 'a-b'.replace('-', 1) }}"] {
        let error = render_template_expr(source).expect_err(source);
        assert!(
            error
                .to_string()
                .contains("replace argument 1 must be a string"),
            "{source}: {error}"
        );
    }
}

#[test]
fn template_strip_methods_reject_a_non_string_argument() {
    for method in ["strip", "lstrip", "rstrip"] {
        let source = format!("{{{{ ' x '.{method}(1) }}}}");
        let error = render_template_expr(&source).expect_err(&source);
        assert!(
            error
                .to_string()
                .contains(&format!("{method} argument 0 must be a string")),
            "{source}: {error}"
        );
    }
}

#[test]
fn template_string_methods_keep_their_reference_results() -> Result<()> {
    for (source, expected) in [
        ("{{ ' x '.strip() }}", "x"),
        ("{{ ' x '.lstrip() }}", "x "),
        ("{{ ' x '.rstrip() }}", " x"),
        ("{{ 'xxaxx'.strip('x') }}", "a"),
        ("{{ 'xxaxx'.lstrip('x') }}", "axx"),
        ("{{ 'xxaxx'.rstrip('x') }}", "xxa"),
        ("{{ 'a-b'.replace('-', '+') }}", "a+b"),
        ("{{ 'abc'.startswith('ab') }}", "True"),
        ("{{ 'abc'.endswith('bc') }}", "True"),
        ("{{ 'a,b'.split(',').1 }}", "b"),
    ] {
        assert_eq!(render_template_expr(source)?, expected, "{source}");
    }
    Ok(())
}
