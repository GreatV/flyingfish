#[cfg(feature = "cuda")]
use anyhow::{Context, Result, ensure};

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
pub(crate) fn cuobjdump_cubin(tag: &str, bytes: &[u8], flags: &[&str]) -> Result<String> {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("ff-{tag}-{}-{seq}.cubin", std::process::id()));
    std::fs::write(&path, bytes).with_context(|| format!("write cubin {tag}"))?;
    let out = std::process::Command::new(cuobjdump_bin())
        .args(flags)
        .arg(&path)
        .output()
        .with_context(|| format!("cuobjdump {tag} {flags:?}"))?;
    let _ = std::fs::remove_file(&path);
    let stderr = String::from_utf8_lossy(&out.stderr);
    ensure!(
        out.status.success(),
        "cuobjdump {tag} {flags:?} status {} {stderr}",
        out.status
    );
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

#[cfg(feature = "cuda")]
pub(crate) fn dump_cubin(tag: &str, bytes: &[u8]) -> Result<(String, String)> {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("ff-{tag}-{}-{seq}.cubin", std::process::id()));
    std::fs::write(&path, bytes).with_context(|| format!("write cubin {tag}"))?;
    let run = |flag: &str| -> Result<String> {
        let out = std::process::Command::new(cuobjdump_bin())
            .arg(flag)
            .arg(&path)
            .output()
            .with_context(|| format!("cuobjdump {tag} {flag}"))?;
        let stderr = String::from_utf8_lossy(&out.stderr);
        ensure!(
            out.status.success(),
            "cuobjdump {tag} {flag} status {} {stderr}",
            out.status
        );
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    };
    let res = (|| Ok((run("-sass")?, run("-res-usage")?)))();
    let _ = std::fs::remove_file(&path);
    res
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
pub(crate) fn spill_count(ops: &[&str]) -> usize {
    ops.iter()
        .filter(|&&o| o == "STL" || o.starts_with("STL.") || o == "LDL" || o.starts_with("LDL."))
        .count()
}

#[cfg(feature = "cuda")]
pub(crate) fn function_resources(dump: &str, function: &str) -> Result<(u32, u32, u32)> {
    let (reg, stack, local, _) = function_resources_full(dump, function)?;
    Ok((reg, stack, local))
}

#[cfg(feature = "cuda")]
pub(crate) fn function_resources_full(dump: &str, function: &str) -> Result<(u32, u32, u32, u32)> {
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
    let shared = block
        .split_whitespace()
        .find_map(|word| word.strip_prefix("SHARED:")?.parse().ok())
        .unwrap_or(0);
    Ok((field("REG:")?, field("STACK:")?, field("LOCAL:")?, shared))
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
