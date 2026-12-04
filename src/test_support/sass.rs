#[cfg(feature = "cuda")]
use anyhow::{Context, Result};

#[cfg(feature = "cuda")]
pub(crate) fn cuobjdump_bin() -> std::path::PathBuf {
    if let Some(home) = std::env::var_os("CUDA_HOME") {
        let candidate = std::path::Path::new(&home).join("bin/cuobjdump");
        if candidate.is_file() {
            return candidate;
        }
    }
    std::path::PathBuf::from("cuobjdump")
}

#[cfg(feature = "cuda")]
pub(crate) fn function_sass<'a>(dump: &'a str, name: &str) -> Option<&'a str> {
    let marker = format!("Function : {name}\n");
    let start = dump.find(&marker)? + marker.len();
    let rest = &dump[start..];
    let end = rest.find("Function :").unwrap_or(rest.len());
    Some(&rest[..end])
}

#[cfg(feature = "cuda")]
pub(crate) fn sass_ops(body: &str) -> Vec<&str> {
    body.split_whitespace()
        .map(|word| word.trim_end_matches(';'))
        .filter(|word| word.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
        .collect()
}

#[cfg(feature = "cuda")]
pub(crate) fn function_resources(dump: &str, function: &str) -> Result<(u32, u32, u32)> {
    let marker = format!("Function {function}:");
    let rest = dump
        .find(&marker)
        .map(|start| &dump[start + marker.len()..])
        .with_context(|| format!("{function} resources"))?;
    let end = rest.find("Function ").unwrap_or(rest.len());
    let block = &rest[..end];
    let field = |name: &str| -> Result<u32> {
        block
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name)?.parse().ok())
            .with_context(|| format!("missing {name}"))
    };
    Ok((field("REG:")?, field("STACK:")?, field("LOCAL:")?))
}

#[cfg(feature = "cuda")]
pub(crate) fn sm90_function_resources(dump: &str, function: &str) -> Result<(u32, u32, u32)> {
    let marker = format!("Function {function}:");
    let rest = dump
        .find(&marker)
        .map(|start| &dump[start + marker.len()..])
        .with_context(|| format!("{function} resources missing"))?;
    let end = rest.find("Function ").unwrap_or(rest.len());
    let block = &rest[..end];
    let field = |name: &str| -> Result<u32> {
        block
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name)?.parse().ok())
            .with_context(|| format!("{function} missing {name}"))
    };
    Ok((field("REG:")?, field("STACK:")?, field("LOCAL:")?))
}

#[cfg(feature = "rocm")]
pub(crate) fn rocm_llvm_bin(tool: &str) -> std::path::PathBuf {
    for var in ["HIP_HOME", "ROCM_PATH"] {
        if let Some(home) = std::env::var_os(var) {
            for rel in [format!("llvm/bin/{tool}"), format!("bin/{tool}")] {
                let candidate = std::path::Path::new(&home).join(rel);
                if candidate.is_file() {
                    return candidate;
                }
            }
        }
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let direct = dir.join(tool);
            if direct.is_file() {
                return direct;
            }
            if let Some(parent) = dir.parent() {
                let llvm = parent.join("llvm/bin").join(tool);
                if llvm.is_file() {
                    return llvm;
                }
            }
        }
    }
    std::path::PathBuf::from(tool)
}

#[cfg(feature = "rocm")]
pub(crate) fn rocm_kernel_disasm<'a>(dump: &'a str, name: &str) -> Option<&'a str> {
    let marker = format!("<{name}>:\n");
    let start = dump.find(&marker)? + marker.len();
    let rest = &dump[start..];
    let end = rest
        .lines()
        .scan(0usize, |offset, line| {
            let pos = *offset;
            *offset += line.len() + 1;
            Some((pos, line))
        })
        .find(|(_, line)| line.ends_with(">:") && line.contains('<'))
        .map(|(pos, _)| pos)
        .unwrap_or(rest.len());
    Some(&rest[..end])
}
