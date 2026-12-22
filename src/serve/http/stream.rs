use super::*;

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

pub(super) async fn respond(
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
