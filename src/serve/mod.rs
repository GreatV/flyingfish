pub mod detok;
pub mod http;
pub mod image;

use crate::model::Model;
use crate::spec::{self, Options as SpecOptions, Step};
use anyhow::{Context, Result, ensure};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use tokio::sync::mpsc as tokio_mpsc;

pub struct Request {
    pub ids: Vec<u32>,
    pub max_new_tokens: usize,
    pub images: Option<image::PreparedInput>,
}

pub struct EngineCommand {
    pub request: Request,
    pub events: tokio_mpsc::Sender<EngineEvent>,
}

pub enum EngineEvent {
    Token(u32),
    Tokens {
        ids: Vec<u32>,
        accepted: usize,
    },
    Done {
        ids: Vec<u32>,
        rounds: usize,
        length_reached: bool,
    },
    Aborted {
        ids: Vec<u32>,
    },
    Failed(String),
}

/// Idle accepts one request; a failed engine stays Unavailable.
#[derive(PartialEq, Eq, Debug)]
pub enum Slot {
    Idle,
    Running,
    Unavailable,
}

impl Slot {
    fn admit(&mut self) -> Result<()> {
        ensure!(
            *self != Slot::Unavailable,
            "unavailable: engine recovery failed"
        );
        ensure!(*self == Slot::Idle, "busy: a request is already running");
        *self = Slot::Running;
        Ok(())
    }
}

pub struct Backend {
    commands: mpsc::Sender<EngineCommand>,
    slot: Arc<Mutex<Slot>>,
    options: SpecOptions,
    vocab_size: usize,
    draft_config: Option<crate::dspark::DraftConfig>,
    mtp: bool,
}

/// Owns admission until the engine has accepted the request.
pub(super) struct Admission {
    commands: mpsc::Sender<EngineCommand>,
    slot: Arc<Mutex<Slot>>,
    pending: bool,
}

impl Admission {
    fn send(mut self, request: Request, events: tokio_mpsc::Sender<EngineEvent>) -> Result<()> {
        if self
            .commands
            .send(EngineCommand { request, events })
            .is_err()
        {
            *self.slot.lock().unwrap_or_else(|error| error.into_inner()) = Slot::Unavailable;
            self.pending = false;
            anyhow::bail!("engine thread has exited");
        }
        self.pending = false;
        Ok(())
    }
}

impl Drop for Admission {
    fn drop(&mut self) {
        if self.pending {
            let mut slot = self.slot.lock().unwrap_or_else(|error| error.into_inner());
            if *slot == Slot::Running {
                *slot = Slot::Idle;
            }
        }
    }
}

impl Backend {
    fn reserve(&self) -> Result<Admission> {
        self.slot
            .lock()
            .map_err(|_| anyhow::anyhow!("slot mutex poisoned"))?
            .admit()?;
        Ok(Admission {
            commands: self.commands.clone(),
            slot: self.slot.clone(),
            pending: true,
        })
    }

    pub fn add_request(
        &self,
        request: Request,
        events: tokio_mpsc::Sender<EngineEvent>,
    ) -> Result<()> {
        self.reserve()?.send(request, events)
    }

    pub fn options(&self) -> SpecOptions {
        self.options.clone()
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }
}

fn load_model(target: &Path, options: &SpecOptions) -> Result<Model> {
    Model::load(
        target,
        options.device,
        options.capacity,
        options.chunk,
        options.backend.clone(),
    )
}

pub fn run(
    target: PathBuf,
    draft: Option<PathBuf>,
    options: SpecOptions,
    tokenizer_dir: PathBuf,
    port: u16,
) -> Result<()> {
    run_inner(target, draft, options, tokenizer_dir, port, None)
}
pub fn run_mtp(
    target: PathBuf,
    options: SpecOptions,
    tokenizer_dir: PathBuf,
    port: u16,
    depth: usize,
) -> Result<()> {
    run_inner(target, None, options, tokenizer_dir, port, Some(depth))
}
fn run_inner(
    target: PathBuf,
    draft: Option<PathBuf>,
    mut options: SpecOptions,
    tokenizer_dir: PathBuf,
    port: u16,
    mtp: Option<usize>,
) -> Result<()> {
    if let Some(draft) = &draft {
        options.backend = options.backend.with_draft(draft);
    }
    let (command_tx, command_rx) = mpsc::channel::<EngineCommand>();
    let slot = Arc::new(Mutex::new(Slot::Idle));
    let (ready_tx, ready_rx) =
        mpsc::channel::<Result<(usize, Option<crate::dspark::DraftConfig>)>>();
    let engine_slot = slot.clone();
    let engine_options = options.clone();
    // The model holds non-Send CUDA handles; readiness carries the load result and vocab size before bind.
    let handle = thread::Builder::new()
        .name("engine".into())
        .spawn(move || {
            let loaded = crate::model_spec::ModelSpec::read(&target).and_then(|spec| {
                let model = if let Some(depth) = mtp {
                    Model::check_resident_vision_budget(&target, &engine_options)
                        .and_then(|()| Model::load_mtp(&target, &engine_options, depth, true))
                        .and_then(|mut model| {
                            model.prepare_resident_vision()?;
                            Ok(model)
                        })
                } else {
                    load_model(&target, &engine_options)
                }?;
                let draft = engine_options
                    .backend
                    .draft_model
                    .as_ref()
                    .map(|_| model.draft_config().cloned())
                    .transpose()?;
                Ok((model, spec, draft))
            });
            let (model, model_spec, draft_config) = match loaded {
                Ok(loaded) => loaded,
                Err(error) => {
                    let _ = ready_tx.send(Err(error));
                    return;
                }
            };
            let _ = ready_tx.send(Ok((model.config.vocab_size, draft_config)));
            engine_loop(
                model,
                engine_options,
                model_spec,
                command_rx,
                engine_slot,
                mtp.is_some(),
            )
        })
        .context("spawn engine thread")?;
    let (vocab_size, draft_config) = ready_rx
        .recv()
        .context("engine thread exited before reporting readiness")??;
    let backend = Backend {
        commands: command_tx,
        slot,
        options,
        vocab_size,
        draft_config,
        mtp: mtp.is_some(),
    };
    http::serve(backend, tokenizer_dir, port, handle)
}

fn engine_loop(
    mut model: Model,
    options: SpecOptions,
    model_spec: crate::model_spec::ModelSpec,
    commands: mpsc::Receiver<EngineCommand>,
    slot: Arc<Mutex<Slot>>,
    mtp: bool,
) {
    while let Ok(EngineCommand { request, events }) = commands.recv() {
        let active_events = events.clone();
        if !run_request(&slot, &active_events, || {
            generate_once(
                &mut model,
                &options,
                &model_spec,
                request,
                events,
                &commands,
                mtp,
            )
        }) {
            break;
        }
    }
}

fn run_request(
    slot: &Mutex<Slot>,
    events: &tokio_mpsc::Sender<EngineEvent>,
    generate: impl FnOnce() -> Result<EngineEvent>,
) -> bool {
    let recovered = std::panic::catch_unwind(std::panic::AssertUnwindSafe(generate));
    let (healthy, terminal) = match recovered {
        Ok(Ok(event)) => (true, event),
        Ok(Err(error)) => {
            let failure = format!("serve recovery failed: {error:#}");
            eprintln!("{failure}");
            (false, EngineEvent::Failed(failure))
        }
        Err(panic) => {
            let detail = panic
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| panic.downcast_ref::<&str>().copied())
                .unwrap_or("non-string panic payload");
            let failure = format!("engine thread panicked: {detail}");
            eprintln!("{failure}");
            (false, EngineEvent::Failed(failure))
        }
    };
    *slot.lock().unwrap_or_else(|error| error.into_inner()) = if healthy {
        Slot::Idle
    } else {
        Slot::Unavailable
    };
    let _ = events.blocking_send(terminal);
    healthy
}

fn generate_once(
    model: &mut Model,
    options: &SpecOptions,
    model_spec: &crate::model_spec::ModelSpec,
    request: Request,
    events: tokio_mpsc::Sender<EngineEvent>,
    commands: &mpsc::Receiver<EngineCommand>,
    mtp: bool,
) -> Result<EngineEvent> {
    let mtp = mtp && request.images.is_none();
    let route = if request.images.is_some() {
        "plain_image"
    } else if mtp {
        "mtp"
    } else {
        "plain"
    };
    let run_options = SpecOptions {
        count: request.max_new_tokens,
        ..options.clone()
    };
    let checked = if mtp {
        crate::mtp::check_request(request.ids.len(), run_options.count, run_options.capacity)
    } else if run_options.backend.draft_model.is_some() {
        model
            .draft_config()
            .and_then(|draft| check_request(&request.ids, &run_options, Some(draft)))
    } else {
        check_request(&request.ids, &run_options, None)
    };
    if let Err(error) = checked {
        return Ok(EngineEvent::Failed(error.to_string()));
    }
    let input_dump = match trace_image_input(model_spec, &request) {
        Ok(path) => path,
        Err(error) => return Ok(EngineEvent::Failed(error.to_string())),
    };
    let mut aborted = false;
    let mut on_event = |event| {
        if events.blocking_send(event).is_err() {
            aborted = true;
            return false;
        }
        match commands.try_recv() {
            Err(mpsc::TryRecvError::Empty) => true,
            Err(mpsc::TryRecvError::Disconnected) | Ok(_) => {
                aborted = true;
                false
            }
        }
    };
    let mut mtp_rounds = 0usize;
    let result = if mtp {
        produce_mtp_events(
            model,
            &request.ids,
            &run_options,
            &mut on_event,
            &mut mtp_rounds,
        )
    } else if run_options.backend.draft_model.is_some() {
        spec::produce_events(
            model,
            &request.ids,
            request
                .images
                .as_ref()
                .map(|images| images.input(&request.ids))
                .as_ref(),
            &run_options,
            None,
            &mut |step| {
                on_event(match step {
                    Step::First(token) => EngineEvent::Token(token),
                    Step::Round(round) => EngineEvent::Tokens {
                        ids: round.output.clone(),
                        accepted: round.accepted,
                    },
                })
            },
        )
    } else {
        produce_plain_events(
            model,
            &request.ids,
            request.images.as_ref(),
            &run_options,
            &mut |token| on_event(EngineEvent::Token(token)),
        )
    };
    let result = result.and_then(|output| {
        model.check_ready()?;
        let mut record = serde_json::json!({"serve_request":{"prefill_ms":output.prefill_ms,"decode_ms":output.decode_ms,"initial_rounds":output.rounds.iter().take(2).collect::<Vec<_>>(),"mtp":mtp,"route":route,"mtp_rounds":mtp_rounds}});
        if std::env::var("FLYINGFISH_SERVE_TRACE_IDS").is_ok_and(|value| value == "1") {
            record["serve_request"]["generated_ids"] = serde_json::json!(output.ids);
            record["serve_request"]["aborted"] = serde_json::json!(aborted);
            record["serve_request"]["input_ids"] = serde_json::json!(request.ids);
            record["serve_request"]["image_input"] = serde_json::json!(input_dump);
        }
        eprintln!("{record}");
        Ok(output)
    });
    match result {
        Ok(output) if aborted => {
            if mtp {
                model.reset_mtp()?;
            } else {
                model.reset()?;
            }
            Ok(EngineEvent::Aborted { ids: output.ids })
        }
        Ok(output) => {
            let eos_hit = !run_options.ignore_eos
                && output
                    .ids
                    .last()
                    .is_some_and(|token| model.config.eos_token_id.contains(token));
            let length_reached = output.ids.len() >= run_options.count && !eos_hit;
            if mtp {
                model.reset_mtp()?;
            }
            Ok(EngineEvent::Done {
                ids: output.ids,
                rounds: if mtp { mtp_rounds } else { output.rounds.len() },
                length_reached,
            })
        }
        Err(error) => {
            let reset = if mtp {
                model.reset_mtp()
            } else {
                model.reset()
            };
            if let Err(reset_error) = reset {
                return Err(reset_error.context(format!("after generation error: {error:#}")));
            }
            Ok(EngineEvent::Failed(error.to_string()))
        }
    }
}

fn trace_image_input(
    spec: &crate::model_spec::ModelSpec,
    request: &Request,
) -> Result<Option<std::path::PathBuf>> {
    if !std::env::var("FLYINGFISH_SERVE_TRACE_IDS").is_ok_and(|v| v == "1") {
        return Ok(None);
    }
    let (Some(images), Some(dir)) = (
        &request.images,
        std::env::var_os("FLYINGFISH_SERVE_TRACE_INPUT_DIR"),
    ) else {
        return Ok(None);
    };
    static SEQUENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let sequence = SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(&dir)?;
    let path = dir.join(format!(
        "image-input-{}-{sequence}.safetensors",
        std::process::id()
    ));
    images.save(spec, &request.ids, &path)?;
    Ok(Some(path))
}

fn check_request(
    ids: &[u32],
    options: &SpecOptions,
    draft: Option<&crate::dspark::DraftConfig>,
) -> Result<()> {
    ensure!(!ids.is_empty(), "prompt must not be empty");
    if options.backend.draft_model.is_some() {
        spec::check(
            ids,
            options,
            draft.context("loaded draft config is missing from request admission")?,
        )
    } else {
        crate::model::check_generation_capacity(ids.len(), options.count, options.capacity)
    }
}

fn produce_plain_events(
    model: &mut Model,
    ids: &[u32],
    images: Option<&image::PreparedInput>,
    options: &SpecOptions,
    on_token: &mut dyn FnMut(u32) -> bool,
) -> Result<spec::Output> {
    model.reset()?;
    let graph = model.graph_decode();
    let output = match images {
        Some(images) => crate::model::generate_multimodal(
            model,
            &images.input(ids),
            options.count,
            options.ignore_eos,
            graph,
            None,
            on_token,
        )?,
        None => crate::model::generate_plain(
            model,
            ids,
            options.count,
            options.ignore_eos,
            graph,
            None,
            on_token,
        )?,
    };
    model.synchronize()?;
    model.check_logits()?;
    model.check_ready()?;
    Ok(spec::Output {
        ids: output.ids,
        rounds: Vec::new(),
        decode_ms: output.decode_ms,
        prefill_ms: output.prefill_ms,
    })
}

fn produce_mtp_events(
    model: &mut Model,
    ids: &[u32],
    options: &SpecOptions,
    on_event: &mut dyn FnMut(EngineEvent) -> bool,
    mtp_rounds: &mut usize,
) -> Result<spec::Output> {
    let mut first = true;
    let graph = model.mtp_graph_mode();
    model
        .generate_mtp_reuse(ids, options, graph, &mut |token_ids, accepted| {
            if first {
                first = false;
            } else {
                *mtp_rounds += 1;
            }
            on_event(EngineEvent::Tokens {
                ids: token_ids.to_vec(),
                accepted,
            })
        })
        .map(|output| spec::Output {
            ids: output.ids,
            rounds: Vec::new(),
            prefill_ms: output.prefill_ms,
            decode_ms: output.decode_ms,
        })
}

#[cfg(test)]
mod tests {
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
}
