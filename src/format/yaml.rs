use anyhow::{Context, Result, bail, ensure};
use std::collections::BTreeMap;

pub(crate) enum Value {
    Scalar(String),
    Sequence(Vec<Value>),
    Mapping(BTreeMap<String, Value>),
}

struct Line {
    number: usize,
    indent: usize,
    text: String,
}

fn strip_comment(line: &str, number: usize) -> Result<String> {
    ensure!(!line.contains('\t'), "yaml line {number} contains a tab");
    let bytes = line.as_bytes();
    let mut quote: Option<u8> = None;
    let mut index = 0usize;
    while index < bytes.len() {
        let character = bytes[index];
        if let Some(open) = quote {
            if character == open {
                if open == b'\'' && bytes.get(index + 1) == Some(&b'\'') {
                    index += 2;
                    continue;
                }
                quote = None;
            }
        } else if (character == b'\'' || character == b'"')
            && (index == 0 || bytes[index - 1] == b' ')
            && bytes.get(index + 1) != Some(&b' ')
        {
            quote = Some(character);
        } else if character == b'#' && (index == 0 || bytes[index - 1] == b' ') {
            return Ok(line[..index].to_owned());
        }
        index += 1;
    }
    ensure!(
        quote.is_none(),
        "yaml line {number} has an unterminated quote"
    );
    Ok(line.to_owned())
}

fn scalar(text: &str, number: usize) -> Result<String> {
    let text = text.trim();
    ensure!(!text.is_empty(), "yaml line {number} has an empty scalar");
    ensure!(
        !text.starts_with(['&', '*', '!', '%', '|', '>'])
            && text != "---"
            && text != "..."
            && !text.starts_with("--- ")
            && !text.starts_with("... "),
        "yaml line {number} uses an unsupported construct: {text}"
    );
    if let Some(stripped) = text.strip_prefix('\'') {
        let inner = stripped
            .strip_suffix('\'')
            .with_context(|| format!("yaml line {number} scalar"))?;
        return Ok(inner.replace("''", "'"));
    }
    if let Some(stripped) = text.strip_prefix('"') {
        let inner = stripped
            .strip_suffix('"')
            .with_context(|| format!("yaml line {number} scalar"))?;
        ensure!(
            !inner.contains('\\'),
            "yaml line {number} uses string escapes"
        );
        return Ok(inner.to_owned());
    }
    ensure!(
        !text.contains(['[', ']', '{', '}']),
        "yaml line {number} scalar has structural characters: {text}"
    );
    Ok(text.to_owned())
}

fn split_key(line: &Line) -> Result<(String, &str)> {
    let text = line.text.trim_start();
    let index = text
        .find(": ")
        .or_else(|| text.strip_suffix(':').map(|_| text.len() - 1));
    let index = index.with_context(|| format!("yaml line {} is not a mapping", line.number))?;
    let key = scalar(&text[..index], line.number)?;
    let value = text[index + 1..].trim();
    Ok((key, value))
}

struct Cursor {
    lines: Vec<Line>,
    position: usize,
}

impl Cursor {
    fn block(&mut self, indent: usize) -> Result<Value> {
        let line = self
            .lines
            .get(self.position)
            .context("yaml block ends early")?;
        if line.text.trim_start().starts_with('-') {
            return self.sequence(indent);
        }
        self.mapping(indent)
    }

    fn sequence(&mut self, indent: usize) -> Result<Value> {
        let mut items = Vec::new();
        while self.position < self.lines.len() {
            let (number, line_indent, text) = {
                let line = &self.lines[self.position];
                if line.indent < indent {
                    break;
                }
                if line.indent == indent && !line.text.trim_start().starts_with('-') {
                    break;
                }
                ensure!(
                    line.indent == indent,
                    "yaml line {} sequence indent",
                    line.number
                );
                (line.number, line.indent, line.text.trim_start().to_owned())
            };
            let rest = text
                .strip_prefix("- ")
                .or_else(|| text.strip_prefix('-'))
                .with_context(|| format!("yaml line {number} sequence item"))?
                .to_owned();
            self.position += 1;
            if rest.trim().is_empty() {
                let child_indent = self
                    .lines
                    .get(self.position)
                    .context("yaml sequence item empty")?
                    .indent;
                ensure!(
                    child_indent > indent,
                    "yaml line {number} sequence item empty"
                );
                items.push(self.block(child_indent)?);
            } else if rest.trim().contains(": ") || rest.trim().ends_with(':') {
                let item = Line {
                    number,
                    indent: line_indent + 2,
                    text: format!("{}{}", " ".repeat(line_indent + 2), rest),
                };
                self.lines.insert(self.position, item);
                items.push(self.mapping(line_indent + 2)?);
            } else if rest.trim_start().starts_with('-') {
                let item = Line {
                    number,
                    indent: line_indent + 2,
                    text: format!("{}{}", " ".repeat(line_indent + 2), rest),
                };
                self.lines.insert(self.position, item);
                items.push(self.sequence(line_indent + 2)?);
            } else {
                items.push(Value::Scalar(scalar(&rest, number)?));
            }
        }
        ensure!(!items.is_empty(), "yaml empty sequence");
        Ok(Value::Sequence(items))
    }

    fn mapping(&mut self, indent: usize) -> Result<Value> {
        let mut map = BTreeMap::new();
        while self.position < self.lines.len() {
            let (number, key, value) = {
                let line = &self.lines[self.position];
                if line.indent < indent {
                    break;
                }
                ensure!(
                    line.indent == indent,
                    "yaml line {} mapping indent",
                    line.number
                );
                let (key, value) = split_key(line)?;
                (line.number, key, value.to_owned())
            };
            self.position += 1;
            let entry = if value.is_empty() {
                let child = self.lines.get(self.position);
                match child {
                    Some(child) if child.indent > indent => self.block(child.indent)?,
                    Some(child)
                        if child.indent == indent && child.text.trim_start().starts_with('-') =>
                    {
                        self.sequence(indent)?
                    }
                    _ => bail!("yaml line {number} key {key} has no value"),
                }
            } else if value.starts_with('[') {
                let inner = value
                    .strip_prefix('[')
                    .and_then(|v| v.strip_suffix(']'))
                    .with_context(|| format!("yaml line {number} flow sequence"))?;
                let mut items = Vec::new();
                for part in inner.split(',') {
                    let part = part.trim();
                    if part.is_empty() {
                        continue;
                    }
                    items.push(Value::Scalar(scalar(part, number)?));
                }
                Value::Sequence(items)
            } else {
                Value::Scalar(scalar(&value, number)?)
            };
            ensure!(
                map.insert(key, entry).is_none(),
                "yaml duplicate key on line {number}"
            );
        }
        ensure!(!map.is_empty(), "yaml empty mapping");
        Ok(Value::Mapping(map))
    }
}

pub(crate) fn parse(text: &str) -> Result<Value> {
    let mut lines = Vec::new();
    for (index, raw) in text.lines().enumerate() {
        let stripped = strip_comment(raw, index + 1)?;
        let trimmed = stripped.trim();
        if trimmed.is_empty() {
            continue;
        }
        ensure!(
            trimmed != "---" && trimmed != "..." && !trimmed.starts_with('%'),
            "yaml line {} document marker or directive",
            index + 1
        );
        let indent = stripped.len() - stripped.trim_start().len();
        lines.push(Line {
            number: index + 1,
            indent,
            text: stripped,
        });
    }
    ensure!(!lines.is_empty(), "yaml document is empty");
    ensure!(lines[0].indent == 0, "yaml first line is indented");
    let mut cursor = Cursor { lines, position: 0 };
    let root = cursor.block(0)?;
    ensure!(
        cursor.position == cursor.lines.len(),
        "yaml trailing content"
    );
    Ok(root)
}

impl Value {
    fn entry(&self, key: &str) -> Result<&Value> {
        let Value::Mapping(map) = self else {
            bail!("yaml value is not a mapping when reading {key}");
        };
        map.get(key)
            .with_context(|| format!("yaml key missing: {key}"))
    }
    pub(crate) fn mapping(&self, key: &str) -> Result<&Value> {
        let value = self.entry(key)?;
        ensure!(
            matches!(value, Value::Mapping(_)),
            "yaml key {key} is not a mapping"
        );
        Ok(value)
    }
    pub(crate) fn sequence(&self, key: &str) -> Result<&[Value]> {
        let value = self.entry(key)?;
        let Value::Sequence(items) = value else {
            bail!("yaml key {key} is not a sequence");
        };
        Ok(items)
    }
    pub(crate) fn text(&self, key: &str) -> Result<&str> {
        let value = self.entry(key)?;
        let Value::Scalar(text) = value else {
            bail!("yaml key {key} is not a scalar");
        };
        Ok(text)
    }
    pub(crate) fn integer(&self, key: &str) -> Result<i64> {
        self.text(key)?
            .parse::<i64>()
            .with_context(|| format!("yaml key {key} is not an integer"))
    }
    pub(crate) fn float(&self, key: &str) -> Result<f64> {
        self.text(key)?
            .parse::<f64>()
            .with_context(|| format!("yaml key {key} is not a float"))
    }
    pub(crate) fn boolean(&self, key: &str) -> Result<bool> {
        match self.text(key)? {
            "true" => Ok(true),
            "false" => Ok(false),
            other => bail!("yaml key {key} is not a boolean: {other}"),
        }
    }
}

pub(crate) fn u32_of(value: &Value, key: &str) -> Result<u32> {
    u32::try_from(value.integer(key)?).with_context(|| key.to_owned())
}
