use super::{Backend, EngineEvent, Request};
use crate::format::detok::Shared;
use anyhow::{Context, Result};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use futures_util::stream::unfold;
use minijinja::{Environment, Value};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::JoinHandle;
use tokio::sync::mpsc as tokio_mpsc;

struct AppState {
    backend: Backend,
    shared: Shared,
    env: Environment<'static>,
    model_name: String,
    bos_token: String,
    request_counter: AtomicU64,
    image_processor: Option<crate::media::image::Processor>,
}

pub fn serve(
    backend: Backend,
    model_dir: std::path::PathBuf,
    port: u16,
    engine: JoinHandle<()>,
) -> Result<()> {
    let shared = Shared::load(&model_dir)?;
    let template_text = read_chat_template(&model_dir)?;
    let env = chat_template_environment(&template_text).context("serve init")?;
    let model_name = model_dir
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "flyingfish".into());
    let bos_token = read_bos_token(&model_dir)?;
    let image_processor = crate::media::image::Processor::load(&model_dir, Some(&shared))?;
    let state = Arc::new(AppState {
        backend,
        shared,
        env,
        model_name,
        bos_token,
        request_counter: AtomicU64::new(0),
        image_processor,
    });
    let app = Router::new()
        .route("/v1/completions", post(completions))
        .route("/v1/chat/completions", post(chat_completions))
        .layer(DefaultBodyLimit::max(128 * 1024 * 1024))
        .with_state(state);
    let listener = std::net::TcpListener::bind(("127.0.0.1", port))
        .with_context(|| format!("bind 127.0.0.1:{port}"))?;
    listener
        .set_nonblocking(true)
        .context("listener nonblocking")?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_io()
        .enable_time()
        .build()
        .context("tokio runtime")?;
    runtime.block_on(async move {
        let listener = tokio::net::TcpListener::from_std(listener)?;
        axum::serve(listener, app)
            .with_graceful_shutdown(shutdown_signal())
            .await
    })?;
    drop(runtime);
    engine
        .join()
        .map_err(|_| anyhow::anyhow!("engine thread panicked"))?;
    Ok(())
}

async fn shutdown_signal() {
    tokio::signal::ctrl_c()
        .await
        .expect("install ctrl-c handler");
}

fn read_bos_token(model_dir: &std::path::Path) -> Result<String> {
    let tok_config: serde_json::Value = serde_json::from_reader(
        std::fs::File::open(model_dir.join("tokenizer_config.json"))
            .with_context(|| format!("open {}", model_dir.display()))?,
    )
    .context("parse tokenizer_config.json")?;
    match tok_config.get("bos_token") {
        None | Some(serde_json::Value::Null) => Ok(String::new()),
        Some(serde_json::Value::String(token)) => Ok(token.clone()),
        _ => anyhow::bail!("tokenizer_config.json bos_token must be a string or null"),
    }
}

fn template_exception(message: String) -> Result<Value, minijinja::Error> {
    Err(minijinja::Error::new(
        minijinja::ErrorKind::InvalidOperation,
        message,
    ))
}

/// String methods the MiniCPM5-2B chat template calls that core minijinja
/// does not provide: lstrip, rstrip, strip, split, replace, startswith,
/// endswith. Anything else stays an unknown-method error.
fn template_string_methods(
    _state: &minijinja::State,
    value: &Value,
    method: &str,
    args: &[Value],
) -> Result<Value, minijinja::Error> {
    let unknown = |name: &str| {
        minijinja::Error::new(
            minijinja::ErrorKind::UnknownMethod,
            format!("value has no method named {name}"),
        )
    };
    if let Some(text) = value.as_str() {
        // Jinja raises for a missing or a non-string argument of every method below.
        let argument = |index: usize| {
            args.get(index).and_then(|a| a.as_str()).ok_or_else(|| {
                minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    format!("{method} argument {index} must be a string"),
                )
            })
        };
        match method {
            "startswith" => return Ok(Value::from(text.starts_with(argument(0)?))),
            "endswith" => return Ok(Value::from(text.ends_with(argument(0)?))),
            "strip" => match args.first() {
                Some(_) => {
                    let chars = argument(0)?;
                    return Ok(Value::from(text.trim_matches(|c| chars.contains(c))));
                }
                None => return Ok(Value::from(text.trim())),
            },
            "lstrip" => match args.first() {
                Some(_) => {
                    let chars = argument(0)?;
                    return Ok(Value::from(text.trim_start_matches(|c| chars.contains(c))));
                }
                None => return Ok(Value::from(text.trim_start())),
            },
            "rstrip" => match args.first() {
                Some(_) => {
                    let chars = argument(0)?;
                    return Ok(Value::from(text.trim_end_matches(|c| chars.contains(c))));
                }
                None => return Ok(Value::from(text.trim_end())),
            },
            "replace" => {
                let from = argument(0)?;
                let to = argument(1)?;
                return Ok(Value::from(text.replace(from, to)));
            }
            "split" => {
                let sep = argument(0)?;
                let parts: Vec<Value> = text.split(sep).map(Value::from).collect();
                return Ok(Value::from(parts));
            }
            _ => return Err(unknown(method)),
        }
    }
    Err(unknown(method))
}

/// Message roles the MiniCPM5-2B chat template renders.
const TEMPLATE_ROLES: [&str; 4] = ["system", "user", "assistant", "tool"];

fn read_chat_template(model_dir: &std::path::Path) -> Result<String> {
    std::fs::read_to_string(model_dir.join("chat_template.jinja"))
        .context("chat_template.jinja missing or unreadable in the model directory")
}

fn parse_generation_tag(inner: &str) -> Option<(&str, &str, &str)> {
    let (ltrim, rest) = match inner.as_bytes().first() {
        Some(b'-') => ("-", &inner[1..]),
        Some(b'+') => ("+", &inner[1..]),
        _ => ("", inner),
    };
    let (body, rtrim) = if !rest.is_empty() && matches!(rest.as_bytes().last(), Some(b'-' | b'+')) {
        let split = rest.len() - 1;
        (&rest[..split], &rest[split..])
    } else {
        (rest, "")
    };
    let keyword = match body.trim() {
        "generation" => "if true",
        "endgeneration" => "endif",
        _ => return None,
    };
    Some((ltrim, keyword, rtrim))
}

/// Replaces `{% generation %}` / `{% endgeneration %}` pass-through tags with
/// `{% if true %}` / `{% endif %}` while keeping trim modifiers.
fn replace_generation_tags(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(open) = rest.find("{%") {
        out.push_str(&rest[..open]);
        rest = &rest[open..];
        let Some(end) = rest[2..].find("%}") else {
            out.push_str(rest);
            return out;
        };
        if let Some((ltrim, kw, rtrim)) = parse_generation_tag(&rest[2..2 + end]) {
            out.push_str("{%");
            out.push_str(ltrim);
            out.push(' ');
            out.push_str(kw);
            out.push(' ');
            out.push_str(rtrim);
            out.push_str("%}");
        } else {
            out.push_str(&rest[..end + 4]);
        }
        rest = &rest[end + 4..];
    }
    out.push_str(rest);
    out
}

/// Compiles a Jinja chat template with pass-through `{% generation %}` support.
fn chat_template_environment(template_text: &str) -> Result<Environment<'static>> {
    let mut env = Environment::new();
    env.set_unknown_method_callback(template_string_methods);
    env.add_function("raise_exception", template_exception);
    env.add_template_owned("chat", replace_generation_tags(template_text))
        .map_err(|e| anyhow::anyhow!("chat template parse: {e}"))?;
    Ok(env)
}

fn bad_request(message: &str) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({"error": {"message": message, "type": "invalid_request_error"}})),
    )
        .into_response()
}

fn busy_response() -> Response {
    (
        StatusCode::CONFLICT,
        Json(json!({"error": {"message": "busy: a request is already running", "type": "server_busy"}})),
    )
        .into_response()
}

fn error_response(message: String) -> Response {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(json!({"error": {"message": message, "type": "server_error"}})),
    )
        .into_response()
}

#[derive(Deserialize)]
struct CommonParams {
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    top_k: Option<serde_json::Value>,
    #[serde(default)]
    n: Option<usize>,
    #[serde(default)]
    logit_bias: Option<serde_json::Value>,
    #[serde(default)]
    presence_penalty: Option<f64>,
    #[serde(default)]
    frequency_penalty: Option<f64>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    stop: Option<serde_json::Value>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    model: Option<String>,
    #[serde(flatten)]
    unrecognized: serde_json::Map<String, serde_json::Value>,
}

#[derive(Deserialize)]
struct CompletionsBody {
    #[serde(default)]
    prompt: Option<serde_json::Value>,
    #[serde(flatten)]
    params: CommonParams,
}

#[derive(Deserialize)]
struct ChatBody {
    #[serde(default)]
    messages: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    chat_template_kwargs: ChatTemplateOptions,
    #[serde(flatten)]
    params: CommonParams,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatTemplateOptions {
    enable_thinking: Option<bool>,
}

fn render_chat(
    env: &Environment<'_>,
    messages: &[serde_json::Value],
    bos_token: &str,
    options: &ChatTemplateOptions,
) -> Result<String, minijinja::Error> {
    let mut context = json!({
        "messages": messages,
        "add_generation_prompt": true,
        "bos_token": bos_token,
    });
    if let Some(thinking) = options.enable_thinking {
        context["enable_thinking"] = json!(thinking);
    }
    env.get_template("chat")?.render(context)
}

/// Renders `chat_template.jinja` for one system message and one user message, with thinking enabled.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn render_image_messages(
    model_dir: &std::path::Path,
    system: &str,
    user: &str,
) -> Result<String> {
    let template_text = read_chat_template(model_dir)?;
    let env = chat_template_environment(&template_text)?;
    let bos = read_bos_token(model_dir)?;
    let messages = [
        json!({"role": "system", "content": system}),
        json!({"role": "user", "content": user}),
    ];
    render_chat(
        &env,
        &messages,
        &bos,
        &ChatTemplateOptions {
            enable_thinking: Some(true),
        },
    )
    .map_err(|e| anyhow::anyhow!("chat template render: {e}"))
}

fn check_greedy(params: &CommonParams) -> Result<(), Box<Response>> {
    if params.temperature.is_some_and(|t| t != 0.0) {
        return Err(Box::new(bad_request(
            "greedy only: temperature must be 0 or absent",
        )));
    }
    if params.top_p.is_some_and(|p| p != 1.0) {
        return Err(Box::new(bad_request(
            "greedy only: top_p must be 1 or absent",
        )));
    }
    if params.top_k.is_some() {
        return Err(Box::new(bad_request("greedy only: top_k is not supported")));
    }
    if params.n.is_some_and(|n| n != 1) {
        return Err(Box::new(bad_request("greedy only: n must be 1")));
    }
    if params.logit_bias.is_some() {
        return Err(Box::new(bad_request(
            "greedy only: logit_bias is not supported",
        )));
    }
    if params.presence_penalty.is_some_and(|p| p != 0.0) {
        return Err(Box::new(bad_request(
            "greedy only: presence_penalty must be 0 or absent",
        )));
    }
    if params.frequency_penalty.is_some_and(|p| p != 0.0) {
        return Err(Box::new(bad_request(
            "greedy only: frequency_penalty must be 0 or absent",
        )));
    }
    if params.stop.is_some() {
        return Err(Box::new(bad_request("stop sequences are not supported")));
    }
    Ok(())
}

/// Rejects a model name other than the loaded model and any non-null
/// parameter the server does not recognize.
fn check_request(state: &AppState, params: &CommonParams) -> Result<(), Box<Response>> {
    if let Some(model) = &params.model
        && *model != state.model_name
    {
        return Err(Box::new(
            (
                StatusCode::NOT_FOUND,
                Json(json!({"error": {
                    "message": format!("model {model:?} is not served; the loaded model is {:?}", state.model_name),
                    "type": "invalid_request_error",
                    "code": "model_not_found"
                }})),
            )
                .into_response(),
        ));
    }
    if let Some((name, _)) = params.unrecognized.iter().find(|(_, v)| !v.is_null()) {
        return Err(Box::new(bad_request(&format!(
            "unsupported parameter {name:?}"
        ))));
    }
    Ok(())
}

/// Resolve max_tokens / max_completion_tokens; both present and unequal is
/// an explicit 400.
fn resolve_max_tokens(params: &CommonParams) -> Result<usize, Box<Response>> {
    match (params.max_tokens, params.max_completion_tokens) {
        (Some(a), Some(b)) if a != b => Err(Box::new(bad_request(
            "max_tokens and max_completion_tokens must agree when both present",
        ))),
        (a, b) => Ok(a.or(b).unwrap_or(256)),
    }
}

fn check_validity(
    state: &AppState,
    ids: &[u32],
    max_tokens: usize,
    image: bool,
) -> Result<(), Box<Response>> {
    let vocab_size = state.backend.vocab_size();
    if let Some(id) = ids.iter().find(|&&id| id as usize >= vocab_size) {
        return Err(Box::new(bad_request(&format!(
            "prompt token id {id} is outside the vocabulary of size {vocab_size}"
        ))));
    }
    let options = crate::generate::speculative::Options {
        count: max_tokens,
        ..state.backend.options()
    };
    (if state.backend.mtp && !image {
        crate::generate::mtp::check_request(ids.len(), max_tokens, options.capacity)
    } else {
        super::check_request(ids, &options, state.backend.draft_config.as_ref())
    })
    .map_err(|error| Box::new(bad_request(&format!("request rejected: {error}"))))
}

fn prompt_to_ids(
    state: &AppState,
    prompt: Option<serde_json::Value>,
) -> Result<Vec<u32>, Box<Response>> {
    match prompt {
        Some(serde_json::Value::String(text)) => state
            .shared
            .encode(&text)
            .map_err(|e| Box::new(bad_request(&format!("tokenize: {e}")))),
        Some(serde_json::Value::Array(items)) => {
            let mut ids = Vec::with_capacity(items.len());
            for item in items {
                let id = item.as_u64().ok_or_else(|| {
                    Box::new(bad_request("prompt arrays must contain only token ids"))
                })?;
                ids.push(
                    u32::try_from(id)
                        .map_err(|_| Box::new(bad_request("prompt id exceeds u32")))?,
                );
            }
            Ok(ids)
        }
        _ => Err(Box::new(bad_request(
            "prompt must be a string or a flat array of token ids",
        ))),
    }
}

fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn next_request_id(state: &AppState, prefix: &str) -> String {
    let seq = state.request_counter.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{}-{seq}", now_secs())
}

fn add_request(
    state: &AppState,
    ids: Vec<u32>,
    max_tokens: usize,
    images: Option<crate::media::image::PreparedInput>,
    admission: Option<super::Admission>,
) -> Result<tokio_mpsc::Receiver<EngineEvent>, Box<Response>> {
    // Each token event carries 1..=remaining tokens, so one request sends at most max_tokens token events and one terminal event.
    let (event_tx, event_rx) = tokio_mpsc::channel::<EngineEvent>(max_tokens + 1);
    let request = Request {
        ids,
        max_new_tokens: max_tokens,
        images,
    };
    let result = match admission {
        Some(admission) => admission.send(request, event_tx),
        None => state.backend.add_request(request, event_tx),
    };
    result.map_err(admission_error)?;
    Ok(event_rx)
}

fn admission_error(error: anyhow::Error) -> Box<Response> {
    let message = error.to_string();
    if message.contains("busy") {
        Box::new(busy_response())
    } else {
        Box::new(error_response(message))
    }
}

async fn completions(
    State(state): State<Arc<AppState>>,
    Json(body): Json<CompletionsBody>,
) -> Response {
    if let Err(response) = check_greedy(&body.params) {
        return *response;
    }
    if let Err(response) = check_request(&state, &body.params) {
        return *response;
    }
    let ids = match prompt_to_ids(&state, body.prompt) {
        Ok(ids) => ids,
        Err(response) => return *response,
    };
    let max_tokens = match resolve_max_tokens(&body.params) {
        Ok(v) => v,
        Err(response) => return *response,
    };
    if let Err(response) = check_validity(&state, &ids, max_tokens, false) {
        return *response;
    }
    let prompt_tokens = ids.len();
    let events = match add_request(&state, ids, max_tokens, None, None) {
        Ok(events) => events,
        Err(response) => return *response,
    };
    let id = next_request_id(&state, "cmpl");
    respond(
        events,
        state,
        id,
        false,
        body.params.stream.unwrap_or(false),
        prompt_tokens,
    )
    .await
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(body): Json<ChatBody>,
) -> Response {
    if let Err(response) = check_greedy(&body.params) {
        return *response;
    }
    if let Err(response) = check_request(&state, &body.params) {
        return *response;
    }
    let mut messages = match body.messages {
        Some(messages) if !messages.is_empty() => messages,
        _ => return bad_request("messages must be a non-empty array"),
    };
    for message in &messages {
        let Some(role) = message.get("role").and_then(|r| r.as_str()) else {
            return bad_request("each message needs string role and content");
        };
        if !message
            .get("content")
            .is_some_and(|c| c.is_string() || c.is_array())
        {
            return bad_request("message content must be a string or content-parts array");
        }
        if !TEMPLATE_ROLES.contains(&role) {
            return bad_request(&format!(
                "role {role:?} is not rendered by the chat template; expected one of {TEMPLATE_ROLES:?}"
            ));
        }
    }
    let max_tokens = match resolve_max_tokens(&body.params) {
        Ok(v) => v,
        Err(response) => return *response,
    };
    let has_media = messages.iter().any(|message| {
        message["content"].as_array().is_some_and(|parts| {
            parts
                .iter()
                .any(|part| matches!(part["type"].as_str(), Some("image_url" | "video_url")))
        })
    });
    let mut admission = None;
    let media = if has_media {
        let reservation = match state.backend.reserve() {
            Ok(reservation) => reservation,
            Err(error) => return *admission_error(error),
        };
        let planning = state.clone();
        match with_admission(reservation, move || {
            let media = prepare_message_media(&planning, &mut messages);
            (media, messages)
        })
        .await
        {
            Ok(((media, planned_messages), reservation)) => {
                messages = planned_messages;
                admission = Some(reservation);
                media
            }
            Err(error) => return error_response(format!("media planning task failed: {error}")),
        }
    } else {
        prepare_message_media(&state, &mut messages)
    };
    let (images, videos) = match media {
        Ok(media) => media,
        Err(error) => return bad_request(&format!("media input: {error}")),
    };
    let rendered = match render_chat(
        &state.env,
        &messages,
        &state.bos_token,
        &body.chat_template_kwargs,
    ) {
        Ok(rendered) => rendered,
        Err(error) => {
            return (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(json!({"error": {"message": format!("chat template render: {error}"), "type": "invalid_request_error"}})),
            )
                .into_response()
        }
    };
    let mut ids = match state.shared.encode_chat(&rendered) {
        Ok(ids) => ids,
        Err(e) => return bad_request(&format!("tokenize: {e}")),
    };
    let images = if images.is_empty() && videos.is_empty() {
        None
    } else {
        let Some(processor) = &state.image_processor else {
            return bad_request("this model does not support image input");
        };
        let expanded_tokens = match processor.expanded_token_count(&ids, &images, &videos) {
            Ok(count) => count,
            Err(error) => return bad_request(&format!("media input: {error}")),
        };
        let pre_options = crate::generate::speculative::Options {
            count: max_tokens,
            ..state.backend.options()
        };
        if let Err(error) = crate::generate::model::check_generation_capacity(
            expanded_tokens,
            max_tokens,
            pre_options.capacity,
        ) {
            return bad_request(&format!("media input: {error}"));
        }
        if pre_options.backend.draft_model.is_some() {
            let probe_ids = vec![0u32; expanded_tokens];
            if let Err(error) = super::check_request(
                &probe_ids,
                &pre_options,
                state.backend.draft_config.as_ref(),
            ) {
                return bad_request(&format!("media input: {error}"));
            }
        }
        let processor = processor.clone();
        let capacity = pre_options.capacity;
        let reservation = admission.take().expect("media planning holds admission");
        let prepared = with_admission(reservation, move || -> Result<_> {
            let images = images
                .into_iter()
                .map(|image| processor.prepare_planned(image))
                .collect::<Result<Vec<_>>>()
                .context("image input")?;
            let videos = videos
                .into_iter()
                .map(|video| processor.prepare_planned_video(video))
                .collect::<Result<Vec<_>>>()
                .context("video input")?;
            processor.expand(&ids, images, videos, capacity)
        })
        .await;
        let prepared = match prepared {
            Ok((prepared, reservation)) => {
                admission = Some(reservation);
                prepared
            }
            Err(error) => {
                return error_response(format!("media preparation task failed: {error}"));
            }
        };
        match prepared {
            Ok((expanded, prepared)) => {
                ids = expanded;
                Some(prepared)
            }
            Err(error) => return bad_request(&format!("media input: {error:#}")),
        }
    };
    if let Err(response) = check_validity(&state, &ids, max_tokens, images.is_some()) {
        return *response;
    }
    let prompt_tokens = ids.len();
    let events = match add_request(&state, ids, max_tokens, images, admission) {
        Ok(events) => events,
        Err(response) => return *response,
    };
    let id = next_request_id(&state, "chatcmpl");
    respond(
        events,
        state,
        id,
        true,
        body.params.stream.unwrap_or(false),
        prompt_tokens,
    )
    .await
}

async fn with_admission<T: Send + 'static>(
    admission: super::Admission,
    prepare: impl FnOnce() -> T + Send + 'static,
) -> Result<(T, super::Admission), tokio::task::JoinError> {
    tokio::task::spawn_blocking(move || (prepare(), admission)).await
}

fn prepare_message_media(
    state: &AppState,
    messages: &mut [serde_json::Value],
) -> Result<(
    Vec<crate::media::image::PlannedImage>,
    Vec<crate::media::image::PlannedVideo>,
)> {
    let mut images = Vec::new();
    let mut videos = Vec::new();
    let mut image_tokens = 0usize;
    let mut video_tokens = 0usize;
    for message in messages {
        let is_system = message["role"] == "system";
        let Some(parts) = message.get_mut("content").and_then(|v| v.as_array_mut()) else {
            continue;
        };
        for part in parts.iter_mut() {
            match part.get("type").and_then(|v| v.as_str()) {
                Some("text") => {
                    if part.get("text").and_then(|v| v.as_str()).is_none() {
                        anyhow::bail!("text content part needs a string text field");
                    }
                }
                Some("image_url") => {
                    anyhow::ensure!(!is_system, "system messages cannot contain images");
                    let processor = state
                        .image_processor
                        .as_ref()
                        .context("this model does not support image input")?;
                    let url = part
                        .get("image_url")
                        .and_then(|v| v.get("url"))
                        .and_then(|v| v.as_str())
                        .context("image_url needs a string url")?;
                    let image = processor.plan_url(url)?;
                    image_tokens = image_tokens
                        .checked_add(processor.image_tokens(&image, images.len())?)
                        .context("image token count overflow")?;
                    let combined_tokens = image_tokens
                        .checked_add(video_tokens)
                        .context("media token count overflow")?;
                    anyhow::ensure!(
                        combined_tokens <= state.backend.options().capacity,
                        "image tokens exceed request capacity before pixel preprocessing"
                    );
                    images.push(image);
                    *part = json!({"type":"image"});
                }
                Some("video_url") => {
                    anyhow::ensure!(!is_system, "system messages cannot contain videos");
                    anyhow::ensure!(
                        state.backend.options().backend.draft_model.is_none(),
                        "video input does not support a draft model"
                    );
                    let object = part
                        .get("video_url")
                        .and_then(|v| v.as_object())
                        .context("video_url needs an object")?;
                    for key in object.keys() {
                        anyhow::ensure!(
                            matches!(
                                key.as_str(),
                                "url" | "max_num_frames" | "stack_frames" | "downsample_mode"
                            ),
                            "unknown video_url field {key}"
                        );
                    }
                    let url = object
                        .get("url")
                        .and_then(|v| v.as_str())
                        .context("video_url needs a string url")?;
                    // Video processor class default and the model card pass 128
                    // (video_processing_minicpmv4_6.py:99, README.md:213/250).
                    let max_num_frames = match object.get("max_num_frames") {
                        None => 128,
                        Some(value) => usize::try_from(
                            value
                                .as_u64()
                                .context("max_num_frames must be a positive integer")?,
                        )
                        .context("max_num_frames exceeds usize")?,
                    };
                    let stack_frames = match object.get("stack_frames") {
                        None => 1,
                        Some(value) => u32::try_from(
                            value
                                .as_u64()
                                .context("stack_frames must be a positive integer")?,
                        )
                        .context("stack_frames exceeds u32")?,
                    };
                    anyhow::ensure!(
                        stack_frames == 1,
                        "stack_frames {stack_frames} is not supported; first support requires stack_frames = 1"
                    );
                    let downsample = match object.get("downsample_mode") {
                        None => "16x",
                        Some(value) => {
                            value.as_str().context("downsample_mode must be a string")?
                        }
                    };
                    anyhow::ensure!(
                        downsample == "16x",
                        "downsample_mode {downsample:?} is not supported; the model uses 16x"
                    );
                    let processor = state
                        .image_processor
                        .as_ref()
                        .context("this model does not support video input")?;
                    // max_slice_nums = 1: the model card's video call (README.md:214); the
                    // processor class default is 9 (video_processing_minicpmv4_6.py:92).
                    let options = crate::media::image::VideoOptions {
                        max_num_frames,
                        stack_frames,
                        max_slice_nums: Some(1),
                    };
                    let capacity = state.backend.options().capacity;
                    let used_tokens = image_tokens
                        .checked_add(video_tokens)
                        .context("media token count overflow")?;
                    let remaining = capacity.saturating_sub(used_tokens);
                    anyhow::ensure!(
                        remaining > 0,
                        "video tokens exceed request capacity before pixel preprocessing"
                    );
                    let video = processor.plan_video(url, options, remaining)?;
                    video_tokens = video_tokens
                        .checked_add(processor.video_tokens(&video)?)
                        .context("video token count overflow")?;
                    let combined_tokens = image_tokens
                        .checked_add(video_tokens)
                        .context("media token count overflow")?;
                    anyhow::ensure!(
                        combined_tokens <= capacity,
                        "video tokens exceed request capacity before pixel preprocessing"
                    );
                    videos.push(video);
                    *part = json!({"type":"video"});
                }
                _ => anyhow::bail!("content part type must be text, image_url or video_url"),
            }
        }
        if parts.iter().all(|p| p["type"] == "text") {
            let text = parts
                .iter()
                .map(|p| {
                    p["text"]
                        .as_str()
                        .context("text content part needs a string text field")
                })
                .collect::<Result<Vec<_>>>()?
                .concat();
            message["content"] = json!(text);
        }
    }
    Ok((images, videos))
}

#[derive(Serialize)]
struct ChatDelta<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'a str>,
    content: &'a str,
}

#[derive(Serialize)]
struct ChatChunkChoice<'a> {
    index: usize,
    delta: ChatDelta<'a>,
    finish_reason: Option<&'a str>,
}

#[derive(Serialize)]
struct ChatChunk<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [ChatChunkChoice<'a>; 1],
}

#[derive(Serialize)]
struct CompletionChunkChoice<'a> {
    index: usize,
    text: &'a str,
    finish_reason: Option<&'a str>,
}

#[derive(Serialize)]
struct CompletionChunk<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [CompletionChunkChoice<'a>; 1],
}

#[derive(Serialize)]
struct ErrorBody<'a> {
    message: &'a str,
    #[serde(rename = "type")]
    kind: &'static str,
}

#[derive(Serialize)]
struct ErrorPayload<'a> {
    error: ErrorBody<'a>,
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

#[derive(Serialize)]
struct ChatMessage<'a> {
    role: &'static str,
    content: &'a str,
}

#[derive(Serialize)]
struct ChatChoice<'a> {
    index: usize,
    message: ChatMessage<'a>,
    finish_reason: &'static str,
}

#[derive(Serialize)]
struct ChatResponse<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [ChatChoice<'a>; 1],
    usage: Usage,
}

#[derive(Serialize)]
struct CompletionChoice<'a> {
    index: usize,
    text: &'a str,
    finish_reason: &'static str,
}

#[derive(Serialize)]
struct CompletionResponse<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [CompletionChoice<'a>; 1],
    usage: Usage,
}

struct StreamCtx {
    model: String,
    id: String,
    created: u64,
    is_chat: bool,
}

async fn respond(
    mut events: tokio_mpsc::Receiver<EngineEvent>,
    state: Arc<AppState>,
    id: String,
    is_chat: bool,
    stream: bool,
    prompt_tokens: usize,
) -> Response {
    if stream {
        let ctx = Box::new(StreamCtx {
            model: state.model_name.clone(),
            id,
            created: now_secs(),
            is_chat,
        });
        let detok = Box::new(state.shared.detok());
        let start = if is_chat {
            StreamState::Role(ctx, events, detok)
        } else {
            StreamState::Running(ctx, events, detok)
        };
        let sse = unfold(start, |stream_state| async move {
            match stream_state {
                StreamState::Role(ctx, events, detok) => {
                    let event = sse_chunk(&ctx, Some("assistant"), "", None);
                    Some((event, StreamState::Running(ctx, events, detok)))
                }
                StreamState::Running(ctx, mut events, mut detok) => match events.recv().await {
                    Some(event) => {
                        let (item, detok_failed) = match sse_event(&event, &ctx, &mut detok) {
                            Ok(item) => (item, false),
                            Err(message) => (sse_error(&message), true),
                        };
                        let next = if detok_failed || matches!(event, EngineEvent::Failed(_)) {
                            StreamState::End
                        } else {
                            match event {
                                EngineEvent::Token(_) | EngineEvent::Tokens { .. } => {
                                    StreamState::Running(ctx, events, detok)
                                }
                                EngineEvent::Done { .. } | EngineEvent::Aborted { .. } => {
                                    StreamState::Sentinel
                                }
                                EngineEvent::Failed(_) => StreamState::End,
                            }
                        };
                        Some((Ok(item), next))
                    }
                    None => Some((Ok(sse_error(ENGINE_EOF)), StreamState::End)),
                },
                StreamState::Sentinel => {
                    Some((Ok(Event::default().data("[DONE]")), StreamState::End))
                }
                StreamState::End => None,
            }
        });
        return Sse::new(sse)
            .keep_alive(KeepAlive::default())
            .into_response();
    }
    let mut generated = Vec::new();
    let finish_reason = loop {
        match events.recv().await {
            Some(EngineEvent::Token(token)) => generated.push(token),
            Some(EngineEvent::Tokens { ids, .. }) => generated.extend_from_slice(&ids),
            Some(EngineEvent::Done { length_reached, .. }) => {
                break if length_reached { "length" } else { "stop" };
            }
            Some(EngineEvent::Aborted { .. }) => break "aborted",
            Some(EngineEvent::Failed(message)) => return error_response(message),
            None => return error_response(ENGINE_EOF.into()),
        }
    };
    let text = match state.shared.decode_ids(&generated) {
        Ok(text) => text,
        Err(error) => return error_response(format!("detokenize failed: {error}")),
    };
    let completion_tokens = generated.len();
    let usage = Usage {
        prompt_tokens,
        completion_tokens,
        total_tokens: prompt_tokens + completion_tokens,
    };
    let created = now_secs();
    if is_chat {
        Json(ChatResponse {
            id: &id,
            object: "chat.completion",
            created,
            model: &state.model_name,
            choices: [ChatChoice {
                index: 0,
                message: ChatMessage {
                    role: "assistant",
                    content: &text,
                },
                finish_reason,
            }],
            usage,
        })
        .into_response()
    } else {
        Json(CompletionResponse {
            id: &id,
            object: "text_completion",
            created,
            model: &state.model_name,
            choices: [CompletionChoice {
                index: 0,
                text: &text,
                finish_reason,
            }],
            usage,
        })
        .into_response()
    }
}

const ENGINE_EOF: &str = "engine stopped before completing the request";

enum StreamState {
    Role(
        Box<StreamCtx>,
        tokio_mpsc::Receiver<EngineEvent>,
        Box<crate::format::detok::Detok>,
    ),
    Running(
        Box<StreamCtx>,
        tokio_mpsc::Receiver<EngineEvent>,
        Box<crate::format::detok::Detok>,
    ),
    Sentinel,
    End,
}

fn sse_event(
    event: &EngineEvent,
    ctx: &StreamCtx,
    detok: &mut crate::format::detok::Detok,
) -> Result<Event, String> {
    match event {
        EngineEvent::Token(token) => {
            let text = detok
                .push(std::slice::from_ref(token))
                .map_err(|error| format!("detokenize failed: {error}"))?;
            sse_chunk(ctx, None, &text, None).map_err(|error| error.to_string())
        }
        EngineEvent::Tokens { ids, .. } => {
            let text = detok
                .push(ids)
                .map_err(|error| format!("detokenize failed: {error}"))?;
            sse_chunk(ctx, None, &text, None).map_err(|error| error.to_string())
        }
        EngineEvent::Done { length_reached, .. } => {
            let text = detok
                .finish()
                .map_err(|error| format!("detokenize failed: {error}"))?;
            let finish = if *length_reached { "length" } else { "stop" };
            sse_chunk(ctx, None, &text, Some(finish)).map_err(|error| error.to_string())
        }
        EngineEvent::Aborted { .. } => {
            let text = detok
                .finish()
                .map_err(|error| format!("detokenize failed: {error}"))?;
            sse_chunk(ctx, None, &text, Some("aborted")).map_err(|error| error.to_string())
        }
        EngineEvent::Failed(message) => sse_json(&ErrorPayload {
            error: ErrorBody {
                message,
                kind: "server_error",
            },
        })
        .map_err(|error| error.to_string()),
    }
}

fn sse_error(message: &str) -> Event {
    sse_json(&ErrorPayload {
        error: ErrorBody {
            message,
            kind: "server_error",
        },
    })
    .unwrap_or_else(|_| {
        Event::default()
            .data("{\"error\":{\"message\":\"serialization failed\",\"type\":\"server_error\"}}")
    })
}

fn sse_json(payload: &impl Serialize) -> Result<Event, axum::Error> {
    Event::default().json_data(payload)
}

fn sse_chunk(
    ctx: &StreamCtx,
    role: Option<&str>,
    text: &str,
    finish: Option<&str>,
) -> Result<Event, axum::Error> {
    if ctx.is_chat {
        sse_json(&ChatChunk {
            id: &ctx.id,
            object: "chat.completion.chunk",
            created: ctx.created,
            model: &ctx.model,
            choices: [ChatChunkChoice {
                index: 0,
                delta: ChatDelta {
                    role,
                    content: text,
                },
                finish_reason: finish,
            }],
        })
    } else {
        sse_json(&CompletionChunk {
            id: &ctx.id,
            object: "text_completion",
            created: ctx.created,
            model: &ctx.model,
            choices: [CompletionChunkChoice {
                index: 0,
                text,
                finish_reason: finish,
            }],
        })
    }
}

#[cfg(test)]
mod tests;
