use super::{Census, HeaderDtype, census};
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::Path;

pub(super) const THINKER_F8_BYTES: u64 = 31205621760;
pub(super) const THINKER_BF16_BYTES: u64 = 3527145216;
pub(super) const THINKER_SHARD_PAYLOAD: u64 = 34732766976;
pub(super) const THINKER_V15_FILE_BYTES: u64 = 34732949272;
pub(super) const VISUAL_PAYLOAD: u64 = 1190533600;
pub(super) const AUDIO_PAYLOAD: u64 = 404967168;
pub(super) const BASE_PAYLOAD: u64 = 65929213696;
pub(super) const BASE_FILE_BYTES: u64 = 65929340192;
pub(super) const BLANKEN_PAYLOAD: u64 = 988065536;
pub(super) const FLASH_TALKER_PAYLOAD: u64 = 3857354880;
pub(super) const TOKENIZER_PAYLOAD: u64 = 682229764;
pub(super) const TALKER220_PAYLOAD: u64 = 1414642708;
pub(super) const EMBED_PAYLOAD: u64 = 777912320;
pub(super) const E2_PAYLOAD: u64 = 3173811844;
pub(super) const HIFT_PAYLOAD: u64 = 83119548;
pub(super) const LORA_PAYLOAD: u64 = 536870912;
pub(super) const CHELSIE_PAYLOAD: u64 = 2198784;
pub(super) const TAG_FLOW_PHRASE: &str = "distilled flow (4 steps, no CFG)";

struct Mismatch {
    total: usize,
    lines: Vec<String>,
}

fn push_diff(mismatch: &mut Mismatch, line: String) {
    mismatch.total += 1;
    if mismatch.lines.len() < 8 {
        mismatch.lines.push(line);
    }
}

fn finish_diff(label: &str, mismatch: Mismatch) -> Result<()> {
    if mismatch.total == 0 {
        return Ok(());
    }
    bail!(
        "{label} json mismatch {}: {}",
        mismatch.total,
        mismatch.lines.join("; ")
    );
}

pub(super) fn expect_json(label: &str, found: &Value, embedded: &str) -> Result<()> {
    let expected: Value =
        serde_json::from_str(embedded).with_context(|| format!("{label} embedded document"))?;
    let mut mismatch = Mismatch {
        total: 0,
        lines: Vec::new(),
    };
    diff_json("", found, &expected, &mut mismatch);
    finish_diff(label, mismatch)
}

fn diff_json(path: &str, found: &Value, expected: &Value, mismatch: &mut Mismatch) {
    match (found, expected) {
        (Value::Object(found_map), Value::Object(expected_map)) => {
            for (key, expected_value) in expected_map {
                let child = child_path(path, key);
                match found_map.get(key) {
                    Some(found_value) => diff_json(&child, found_value, expected_value, mismatch),
                    None => push_diff(mismatch, format!("missing {child}")),
                }
            }
            for key in found_map.keys() {
                if !expected_map.contains_key(key) {
                    push_diff(mismatch, format!("unexpected {}", child_path(path, key)));
                }
            }
        }
        (Value::Array(found_items), Value::Array(expected_items)) => {
            if found_items.len() != expected_items.len() {
                push_diff(
                    mismatch,
                    format!(
                        "{path} len {} != {}",
                        found_items.len(),
                        expected_items.len()
                    ),
                );
            }
            for (index, (found_value, expected_value)) in
                found_items.iter().zip(expected_items).enumerate()
            {
                diff_json(
                    &format!("{path}[{index}]"),
                    found_value,
                    expected_value,
                    mismatch,
                );
            }
        }
        (Value::Number(found_number), Value::Number(expected_number))
            if found_number == expected_number => {}
        (Value::String(found_text), Value::String(expected_text))
            if found_text == expected_text => {}
        (Value::Bool(found_bit), Value::Bool(expected_bit)) if found_bit == expected_bit => {}
        (Value::Null, Value::Null) => {}
        _ => push_diff(
            mismatch,
            format!("{path} {} != {}", brief(found), brief(expected)),
        ),
    }
}

fn child_path(path: &str, key: &str) -> String {
    if path.is_empty() {
        key.to_string()
    } else {
        format!("{path}.{key}")
    }
}

fn brief(value: &Value) -> String {
    let text = value.to_string();
    if text.chars().count() <= 60 {
        return text;
    }
    let truncated: String = text.chars().take(60).collect();
    format!("{truncated}...")
}

pub(super) fn expect_config_file(label: &str, path: &Path, embedded: &str) -> Result<Value> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {label}"))?;
    let found: Value = serde_json::from_str(&text).with_context(|| format!("parse {label}"))?;
    expect_json(label, &found, embedded)?;
    Ok(found)
}

pub(super) fn expect_census(label: &str, found: &Census, expected: &Census) -> Result<()> {
    let mut missing = Vec::new();
    let mut extra = Vec::new();
    let mut mismatch = Vec::new();
    for (name, expected_header) in expected {
        match found.get(name) {
            None => missing.push(name.clone()),
            Some(found_header) if found_header != expected_header => mismatch.push(format!(
                "{name} {} {:?} != {} {:?}",
                found_header.dtype.as_str(),
                found_header.shape,
                expected_header.dtype.as_str(),
                expected_header.shape
            )),
            Some(_) => {}
        }
    }
    for name in found.keys() {
        if !expected.contains_key(name) {
            extra.push(name.clone());
        }
    }
    if missing.is_empty() && extra.is_empty() && mismatch.is_empty() {
        return Ok(());
    }
    bail!(
        "{label} missing {} [{}]; extra {} [{}]; mismatch {} [{}]",
        missing.len(),
        preview(&missing),
        extra.len(),
        preview(&extra),
        mismatch.len(),
        preview(&mismatch)
    )
}

fn preview(items: &[String]) -> String {
    items.iter().take(8).cloned().collect::<Vec<_>>().join(", ")
}

fn is_text_linear(name: &str) -> bool {
    name.starts_with("language_model.model.layers.")
        && (name.contains(".self_attn.") || name.contains(".mlp."))
        && name.ends_with("_proj.weight")
}

pub(super) fn check_thinker_shard_union(found: &Census) -> Result<()> {
    if let Some(name) = found.keys().find(|name| name.starts_with("model.visual")) {
        bail!("v15 union contains {name}");
    }
    for (name, header) in found {
        if !is_text_linear(name) {
            continue;
        }
        ensure!(
            header.dtype == HeaderDtype::F8E4M3,
            "{name} dtype {}",
            header.dtype.as_str()
        );
        let scale_name = format!("{name}_scale");
        let scale = found
            .get(&scale_name)
            .with_context(|| format!("missing {scale_name}"))?;
        ensure!(
            scale.dtype == HeaderDtype::Bf16,
            "{scale_name} dtype {}",
            scale.dtype.as_str()
        );
        let rows = header
            .shape
            .first()
            .copied()
            .with_context(|| format!("{name} rank"))?;
        ensure!(
            scale.shape == [rows, 1],
            "{scale_name} shape {:?}",
            scale.shape
        );
    }
    expect_census(
        "thinker shard union",
        found,
        &census::thinker_shard_union()?,
    )
}

pub(super) fn check_bf16_base_against_thinker(base: &Census) -> Result<()> {
    let thinker = census::thinker_shard_union()?;
    let mut scales = 0u64;
    let mut dtype_diffs = 0u64;
    let mut same = 0u64;
    for (name, thinker_header) in &thinker {
        if name.ends_with(".weight_scale") {
            ensure!(!base.contains_key(name), "base contains scale {name}");
            scales += 1;
            continue;
        }
        let base_header = base
            .get(name)
            .with_context(|| format!("base missing {name}"))?;
        ensure!(base_header.shape == thinker_header.shape, "{name} shape");
        if base_header.dtype == thinker_header.dtype {
            same += 1;
        } else {
            ensure!(
                thinker_header.dtype == HeaderDtype::F8E4M3
                    && base_header.dtype == HeaderDtype::Bf16,
                "{name} dtype pair {} {}",
                thinker_header.dtype.as_str(),
                base_header.dtype.as_str()
            );
            dtype_diffs += 1;
        }
    }
    for name in base.keys() {
        ensure!(thinker.contains_key(name), "base extra {name}");
    }
    ensure!(scales == 448, "scale count {scales}");
    ensure!(dtype_diffs == 448, "dtype diff count {dtype_diffs}");
    ensure!(same == 560, "shared dtype count {same}");
    ensure!(base.len() == 1008, "base len {}", base.len());
    expect_census("bf16 base", base, &census::base_bf16_census()?)
}

fn lora_module(name: &str) -> Result<(&str, bool)> {
    let rest = name
        .strip_prefix("base_model.model.")
        .with_context(|| format!("lora prefix {name}"))?;
    if let Some(module) = rest.strip_suffix(".lora_A.weight") {
        return Ok((module, true));
    }
    if let Some(module) = rest.strip_suffix(".lora_B.weight") {
        return Ok((module, false));
    }
    bail!("lora name {name}")
}

pub(super) fn check_lora_on_bf16_base(lora: &Census, base: &Census) -> Result<()> {
    for (name, header) in lora {
        let (module, is_a) = lora_module(name)?;
        let base_header = base
            .get(&format!("{module}.weight"))
            .with_context(|| format!("base module {module}"))?;
        ensure!(
            base_header.dtype == HeaderDtype::Bf16,
            "{module} base dtype {}",
            base_header.dtype.as_str()
        );
        ensure!(base_header.shape.len() == 2, "{module} rank");
        let out = base_header.shape[0];
        let inn = base_header.shape[1];
        ensure!(
            header.dtype == HeaderDtype::F32,
            "{name} dtype {}",
            header.dtype.as_str()
        );
        let want = if is_a { [16, inn] } else { [out, 16] };
        ensure!(
            header.shape.as_slice() == want,
            "{name} shape {:?}",
            header.shape
        );
    }
    expect_census("lora", lora, &census::lora_census()?)
}

pub(super) fn check_blanken(found: &Census) -> Result<()> {
    if let Some(name) = found.keys().find(|name| name.contains("lm_head")) {
        bail!("BlankEN contains {name}");
    }
    expect_census("BlankEN", found, &census::blanken_census()?)
}

pub fn reject_flash_encoder_names<I, S>(names: I) -> Result<()>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let census = census::flash_tokenizer_census()?;
    let encoders: BTreeSet<&str> = census
        .keys()
        .filter(|name| name.starts_with("encoder."))
        .map(String::as_str)
        .collect();
    ensure!(encoders.len() == 225, "encoder contract {}", encoders.len());
    for name in names {
        let name = name.as_ref();
        if encoders.contains(name) {
            bail!("flash encoder key {name}");
        }
    }
    Ok(())
}

fn prefixed_count(census: &Census, prefix: &str) -> usize {
    census
        .keys()
        .filter(|name| name.starts_with(prefix))
        .count()
}

pub(super) fn check_tokenizer(found: &Census) -> Result<()> {
    let expected = census::flash_tokenizer_census()?;
    let encoders = prefixed_count(&expected, "encoder.");
    let decoders = prefixed_count(&expected, "decoder.");
    ensure!(encoders == 225, "encoder contract {encoders}");
    ensure!(decoders == 271, "decoder contract {decoders}");
    ensure!(encoders + decoders == expected.len(), "tokenizer prefix");
    let found_encoders = prefixed_count(found, "encoder.");
    ensure!(found_encoders == 225, "encoder tensors {found_encoders}");
    expect_census("speech tokenizer", found, &expected)
}

pub(super) fn check_e2e_width(config: &Value, embed: &Census) -> Result<()> {
    let hidden = config
        .get("hidden_size")
        .and_then(Value::as_i64)
        .context("talker220 hidden_size")?;
    ensure!(hidden == 16, "talker220 hidden_size {hidden}");
    let emb = embed.get("emb").context("missing emb")?;
    ensure!(
        emb.dtype == HeaderDtype::Bf16,
        "emb dtype {}",
        emb.dtype.as_str()
    );
    ensure!(emb.shape == [151936, 2560], "emb shape {:?}", emb.shape);
    let width = i64::try_from(emb.shape[1]).context("emb width")?;
    ensure!(width != hidden, "emb width {width} equals hidden_size");
    Ok(())
}

fn inference_cfg_rate(yaml: &str) -> Result<&str> {
    for line in yaml.lines() {
        if let Some(rest) = line.trim().strip_prefix("inference_cfg_rate:") {
            return Ok(rest.trim());
        }
    }
    bail!("inference_cfg_rate missing")
}

pub(super) fn check_tag_cfg_conflict(yaml: &str, readme: &str) -> Result<()> {
    let rate = inference_cfg_rate(yaml)?;
    ensure!(rate == "0.7", "inference_cfg_rate {rate}");
    ensure!(readme.contains(TAG_FLOW_PHRASE), "README flow line");
    Ok(())
}

pub(super) fn check_e2e_step_conflict(steps: i64, readme: &str) -> Result<()> {
    ensure!(steps == 4, "e2 steps {steps}");
    ensure!(readme.contains("2-step"), "README step line");
    Ok(())
}

pub(super) fn assert_code_predictor_flags(config: &Value) -> Result<()> {
    let predictor = &config["talker_config"]["code_predictor_config"];
    ensure!(
        predictor["use_bfloat16"] == Value::Bool(false),
        "code_predictor use_bfloat16"
    );
    ensure!(predictor["dtype"].is_null(), "code_predictor dtype");
    Ok(())
}

pub(super) fn require_substr(label: &str, text: &str, needle: &str) -> Result<()> {
    ensure!(text.contains(needle), "{label} missing {needle}");
    Ok(())
}

fn count_indexed(census: &Census, prefix: &str) -> Result<usize> {
    let head = format!("{prefix}.");
    let mut ids = BTreeSet::new();
    for name in census.keys() {
        let Some(rest) = name.strip_prefix(&head) else {
            continue;
        };
        let index = rest.split('.').next().context("block index")?;
        let n: usize = index
            .parse()
            .with_context(|| format!("{prefix} index {index}"))?;
        ids.insert(n);
    }
    let count = ids.len();
    ensure!(ids.into_iter().eq(0..count), "{prefix} indexes");
    Ok(count)
}

pub(super) fn check_e2_blocks(config: &Value, tensors: &Census) -> Result<()> {
    let la = json_usize(&config["La"], "La")?;
    let lf = json_usize(&config["Lf"], "Lf")?;
    ensure!(
        count_indexed(tensors, "adapter.ad.ablocks")? == la,
        "ablocks"
    );
    ensure!(
        count_indexed(tensors, "adapter.ad.fblocks")? == lf,
        "fblocks"
    );
    // e2/config.json has no transformer depth field. 22 blocks.
    ensure!(
        count_indexed(tensors, "decoder.estimator.transformer_blocks")? == 22,
        "e2 blocks"
    );
    Ok(())
}

fn json_usize(value: &Value, label: &str) -> Result<usize> {
    let n = value.as_u64().with_context(|| label.to_string())?;
    usize::try_from(n).with_context(|| label.to_string())
}

pub(super) fn census_bytes(census: &Census, dtype: HeaderDtype) -> Result<u64> {
    let mut total = 0u64;
    for tensor in census.values() {
        if tensor.dtype == dtype {
            total = total.checked_add(tensor.nbytes()?).context("payload")?;
        }
    }
    Ok(total)
}

pub(super) fn take_prefix(census: &Census, prefix: &str) -> Census {
    census
        .iter()
        .filter(|(name, _)| name.starts_with(prefix))
        .map(|(name, tensor)| (name.clone(), tensor.clone()))
        .collect()
}
