use super::*;

pub(super) fn read_bos_token(model_dir: &std::path::Path) -> Result<String> {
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
pub(super) fn template_string_methods(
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
pub(super) const TEMPLATE_ROLES: [&str; 4] = ["system", "user", "assistant", "tool"];

pub(super) fn read_chat_template(model_dir: &std::path::Path) -> Result<String> {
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
pub(super) fn chat_template_environment(template_text: &str) -> Result<Environment<'static>> {
    let mut env = Environment::new();
    env.set_unknown_method_callback(template_string_methods);
    env.add_function("raise_exception", template_exception);
    env.add_template_owned("chat", replace_generation_tags(template_text))
        .map_err(|e| anyhow::anyhow!("chat template parse: {e}"))?;
    Ok(env)
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ChatTemplateOptions {
    pub(super) enable_thinking: Option<bool>,
}

pub(super) fn render_chat(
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
