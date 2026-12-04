use std::{
    collections::BTreeSet,
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

#[path = "src/build_arch.rs"]
mod build_arch;
#[path = "src/build_cache.rs"]
mod build_cache;

fn resolve_kernel_cache(out: &Path) -> Option<PathBuf> {
    println!("cargo:rerun-if-env-changed=FF_KERNEL_CACHE_DIR");
    build_cache::resolve_cache_dir(out, env::var_os("FF_KERNEL_CACHE_DIR").as_deref())
}

fn build_workers(task_count: usize) -> usize {
    build_cache::worker_count(
        env::var_os("NUM_JOBS").as_deref(),
        env::var_os("CARGO_BUILD_JOBS").as_deref(),
        task_count,
    )
}

fn digest_env_vars(vars: &[&str]) -> String {
    let mut h = build_cache::Hasher::new();
    for var in vars {
        println!("cargo:rerun-if-env-changed={var}");
        h.update_str(var);
        match env::var_os(var) {
            Some(val) => {
                h.update_str("set");
                h.update_framed(val.as_encoded_bytes());
            }
            None => h.update_str("unset"),
        }
    }
    h.finish_hex()
}

fn host_cxx_version() -> String {
    let ccbin = match env::var_os("NVCC_CCBIN") {
        Some(val) if !val.is_empty() => {
            let path = PathBuf::from(val);
            if path.is_dir() {
                path.join("g++")
            } else {
                path
            }
        }
        _ => PathBuf::from("g++"),
    };
    let out = Command::new(&ccbin)
        .arg("--version")
        .output()
        .unwrap_or_else(|e| panic!("cannot execute host C++ compiler {}: {e}", ccbin.display()));
    assert!(
        out.status.success(),
        "host C++ compiler {} --version failed:\n{}",
        ccbin.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

// A build list with no sm80+ architecture has no FA2 image.
// ff_profile_push and ff_profile_pop are empty in that build.
const FA2_ABSENT_CU: &str = r#"extern "C" {
const char* ff_fa2_error() { return "FA2 is sm80+"; }

int ff_fa2_run(void*, void*, void*, void*, void*, int, int, int, int, int, int, long long, int,
               void*) {
    return -1;
}

int ff_fa2_run_window(void*, void*, void*, void*, void*, int, int, int, int, int, int, long long,
                      int, int, void*) {
    return -1;
}

void ff_profile_push(const char*) {}
void ff_profile_pop() {}
}
"#;

struct DeviceJob {
    sm: u32,
    rustflags: String,
    filename: String,
    cubin: PathBuf,
    key: String,
}

fn strip_cargo_env(command: &mut Command) {
    for key in [
        "RUSTUP_TOOLCHAIN",
        "RUSTC",
        "RUSTDOC",
        "RUSTC_WRAPPER",
        "RUSTC_WORKSPACE_WRAPPER",
        "CARGO_ENCODED_RUSTFLAGS",
        "CARGO_MAKEFLAGS",
    ] {
        command.env_remove(key);
    }
}

fn compile_device(
    repo_root: &Path,
    out: &Path,
    nvcc: &Path,
    archs: &[u32],
    cache_dir: Option<&Path>,
    index: &mut String,
) {
    println!("cargo:rerun-if-changed=device");
    let pin = fs::read_to_string("device/rust-toolchain.toml").expect("read device toolchain");
    let pin = pin
        .lines()
        .find_map(|line| {
            line.strip_prefix("channel = \"")
                .and_then(|s| s.strip_suffix('"'))
        })
        .expect("device toolchain channel missing")
        .to_owned();
    let ptxas = nvcc.with_file_name("ptxas");

    let mut rustc_cmd = Command::new("rustup");
    rustc_cmd.args(["run", &pin, "rustc", "-vV"]);
    strip_cargo_env(&mut rustc_cmd);
    let rustc_out = rustc_cmd
        .output()
        .expect("cannot run the installed device toolchain; see README prerequisites");
    assert!(
        rustc_out.status.success(),
        "device rustc {pin} -vV failed:\n{}",
        String::from_utf8_lossy(&rustc_out.stderr)
    );
    let rustc_vv = String::from_utf8_lossy(&rustc_out.stdout).into_owned();

    let ptxas_out = Command::new(&ptxas)
        .arg("--version")
        .output()
        .expect("cannot execute ptxas");
    assert!(ptxas_out.status.success(), "ptxas --version failed");
    let ptxas_version = String::from_utf8_lossy(&ptxas_out.stdout).into_owned();

    let mut tree_hasher = build_cache::Hasher::new();
    let device_deps = build_cache::hash_directory_tree(
        &mut tree_hasher,
        repo_root,
        Path::new("device"),
        &["target"],
    )
    .expect("cannot hash device directory");
    for dep in device_deps {
        println!("cargo:rerun-if-changed={dep}");
    }
    let tree_digest = tree_hasher.finish_hex();

    const SM80_LB3: &[&str] = &[
        "attention_prefill_d128",
        "attention_prefill_d128_bidirectional",
        "attention_prefill_d128_bidirectional_rows",
        "attention_prefill_d128_prefix",
        "attention_prefill_d128_window",
        "attention_prefill_d72_bidirectional",
    ];
    let mut jobs = Vec::with_capacity(archs.len());
    for &sm in archs {
        let rustflags = if sm < 80 {
            format!("-C target-cpu=sm_{sm} --cfg ff_sm75")
        } else if sm == 80 {
            format!("-C target-cpu=sm_{sm} --cfg ff_sm80")
        } else if sm == 86 {
            format!("-C target-cpu=sm_{sm} --cfg ff_sm86")
        } else if sm == 120 {
            format!("-C target-cpu=sm_{sm} --cfg ff_sm120")
        } else {
            format!("-C target-cpu=sm_{sm}")
        };
        let filename = format!("attention_native_sm{sm}.cubin");
        let mut h = build_cache::Hasher::new();
        h.update_str(build_cache::CACHE_SCHEMA);
        h.update_str("device");
        h.update_str(env::consts::OS);
        h.update_str(env::consts::ARCH);
        h.update_str(&pin);
        h.update_str(&rustc_vv);
        h.update_str(&ptxas_version);
        h.update_str(&sm.to_string());
        h.update_str(&rustflags);
        h.update_str("-O3");
        if sm == 80 {
            h.update_str("sm80_d128_lb3");
            for sym in SM80_LB3 {
                h.update_str(sym);
            }
        }
        h.update_str(&tree_digest);
        jobs.push(DeviceJob {
            sm,
            rustflags,
            cubin: out.join(&filename),
            filename,
            key: h.finish_hex(),
        });
    }

    let total_budget = build_workers(usize::MAX);
    let workers = build_workers(jobs.len());
    let per_device_jobs = (total_budget / workers).max(1).to_string();
    let hits = AtomicUsize::new(0);
    let compiled = AtomicUsize::new(0);

    build_cache::run_parallel(&jobs, workers, |_worker_id, job| {
        if let Some(dir) = cache_dir
            && build_cache::try_load(
                dir,
                &job.key,
                "cubin",
                build_cache::ArtifactKind::Cubin,
                &job.cubin,
            )
            .map_err(|e| format!("device cache load sm_{}: {e}", job.sm))?
        {
            hits.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        let sm = job.sm;
        let target = out.join(format!("device-sm{sm}"));
        let mut command = Command::new("rustup");
        command.args([
            "run",
            &pin,
            "cargo",
            "build",
            "--manifest-path",
            "device/Cargo.toml",
            "--target",
            "nvptx64-nvidia-cuda",
            "-Z",
            "build-std=core",
            "--release",
            "--offline",
            "-j",
            &per_device_jobs,
        ]);
        strip_cargo_env(&mut command);
        let result = command
            .env("CARGO_TARGET_DIR", &target)
            .env("RUSTFLAGS", &job.rustflags)
            .output()
            .map_err(|e| format!("cannot run the installed device toolchain: {e}"))?;
        if !result.status.success() {
            return Err(format!(
                "device build {pin} sm_{sm} failed:\n{}\n{}",
                String::from_utf8_lossy(&result.stdout),
                String::from_utf8_lossy(&result.stderr)
            ));
        }
        let ptx_path = target.join("nvptx64-nvidia-cuda/release/flyingfish_device.ptx");
        let ptx = fs::read_to_string(&ptx_path)
            .map_err(|e| format!("read native attention PTX sm_{sm}: {e}"))?;
        let (prefix, declared, suffix) = ptx
            .split_once("\n.version ")
            .and_then(|(prefix, rest)| {
                rest.split_once('\n')
                    .map(|(version, suffix)| (prefix, version, suffix))
            })
            .ok_or_else(|| format!("native attention sm_{sm} PTX has no .version"))?;
        let version = declared
            .split_once('.')
            .and_then(|(major, minor)| {
                Some((major.parse::<u32>().ok()?, minor.parse::<u32>().ok()?))
            })
            .ok_or_else(|| format!("invalid native attention sm_{sm} PTX version: {declared}"))?;
        // cvt.f32.bf16 requires PTX 7.1 on sm_80 and later.
        let (major, minor) = if ptx
            .split_ascii_whitespace()
            .any(|word| word == "cvt.f32.bf16")
        {
            version.max((7, 1))
        } else {
            version
        };
        let mut patched = if (major, minor) != version {
            Some(format!("{prefix}\n.version {major}.{minor}\n{suffix}"))
        } else {
            None
        };
        if sm == 80 {
            let mut text = patched.take().unwrap_or(ptx);
            for sym in SM80_LB3 {
                let needle = format!(".visible .entry {sym}(");
                let start = text
                    .find(&needle)
                    .ok_or_else(|| format!("native attention sm_80 PTX missing {sym}"))?;
                let close_paren = text[start..]
                    .find(')')
                    .ok_or_else(|| format!("native attention sm_80 PTX malformed {sym}"))?;
                let open_brace = text[start + close_paren..]
                    .find('{')
                    .ok_or_else(|| format!("native attention sm_80 PTX missing body for {sym}"))?;
                let insert_at = start + close_paren + open_brace;
                text.insert_str(insert_at, "\n.maxntid 128, 1, 1\n.minnctapersm 3\n");
            }
            patched = Some(text);
        }
        let ptx_path = if let Some(text) = patched {
            let assembler_input = target.join("attention_native.ptx");
            fs::write(&assembler_input, text)
                .map_err(|e| format!("set native attention PTX ISA sm_{sm}: {e}"))?;
            assembler_input
        } else {
            ptx_path
        };
        let result = Command::new(&ptxas)
            .args(["-O3", "-v"])
            .arg(format!("-arch=sm_{sm}"))
            .arg(&ptx_path)
            .arg("-o")
            .arg(&job.cubin)
            .output()
            .map_err(|e| format!("cannot assemble native Rust attention sm_{sm}: {e}"))?;
        if !result.status.success() {
            return Err(format!(
                "native attention ptxas sm_{sm} with PTX {major}.{minor} failed:\n{}",
                String::from_utf8_lossy(&result.stderr)
            ));
        }
        if let Some(dir) = cache_dir {
            build_cache::store_atomic(
                dir,
                &job.key,
                "cubin",
                build_cache::ArtifactKind::Cubin,
                &job.cubin,
            )
            .map_err(|e| format!("device cache store sm_{sm}: {e}"))?;
        }
        compiled.fetch_add(1, Ordering::Relaxed);
        Ok(())
    })
    .unwrap_or_else(|e| panic!("{e}"));

    println!(
        "cargo:warning=CUDA device: total={} cache_hits={} compiled={} workers={}",
        jobs.len(),
        hits.load(Ordering::Relaxed),
        compiled.load(Ordering::Relaxed),
        workers
    );
    for job in &jobs {
        index.push_str(&format!(
            "(\"attention_native\", {}) => Some(include_bytes!(concat!(env!(\"OUT_DIR\"), \"/\", {:?}))),\n",
            job.sm, job.filename
        ));
    }
}

fn architectures() -> Vec<u32> {
    let mut selected: Option<(String, Vec<u32>)> = None;
    for key in [
        "CUDA_ARCH_LIST",
        "TORCH_CUDA_ARCH_LIST",
        "CMAKE_CUDA_ARCHITECTURES",
    ] {
        println!("cargo:rerun-if-env-changed={key}");
        let value = match env::var(key) {
            Ok(value) => Some(value),
            Err(env::VarError::NotPresent) => None,
            Err(error) => panic!("{key}: {error}"),
        };
        if let Some(value) = value {
            let archs = build_arch::parse(&value).unwrap_or_else(|e| panic!("{key}: {e}"));
            if let Some((previous, values)) = &selected {
                assert_eq!(
                    *values, archs,
                    "CUDA architecture variables disagree: {previous} and {key}"
                );
            } else {
                selected = Some((key.into(), archs));
            }
        }
    }
    let (source, archs) = if let Some(value) = selected {
        value
    } else {
        let output = Command::new("nvidia-smi")
            .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
            .output()
            .expect("cannot query CUDA architectures; set CUDA_ARCH_LIST");
        assert!(
            output.status.success(),
            "nvidia-smi architecture query failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text =
            String::from_utf8(output.stdout).expect("nvidia-smi returned non-UTF8 architectures");
        (
            "nvidia-smi".into(),
            build_arch::parse(&text)
                .unwrap_or_else(|e| panic!("nvidia-smi architecture query: {e}")),
        )
    };
    println!("cargo:warning=CUDA architectures={archs:?} source={source} native cubins only");
    archs
}

const ROCM_KERNELS: &[&str] = &[
    "embed",
    "embed_rmsnorm",
    "norm",
    "add_rmsnorm_capture",
    "rope",
    "rope_kv",
    "act",
    "sample",
    "attention",
    "q38_common",
    "q38_vision_io",
    "vision_attn",
    "vision_rope",
    "vision_ops",
    "gemm_skinny",
    "fp8_linear",
    "convrot",
    "q4_0_linear",
    "mhc",
    "quantize",
    "latent_compress",
    "latent_window_attention",
    "index_score",
    "dsa",
    "topk",
    "gated_residual",
    "moe_route",
    "moe_ffn",
    "moe_combine",
    "moe_prefill",
    "gdn/gdn_conv",
    "gdn/gdn_prep",
    "gdn/gdn_recurrent",
    "gdn/gdn_rstep",
    "gdn/gdn_chunked",
    "tcmqa",
    "tcmqa_d256",
    "markov",
    "tree/meta",
    "tree/tree_rope_kv",
    "flow",
    "modulate",
    "speech_ops",
    "mhc_mixes_rows",
];

fn wave32_rdna_arch(arch: &str) -> bool {
    let Some(number) = arch.strip_prefix("gfx") else {
        return false;
    };
    number.len() == 4
        && number.bytes().all(|byte| byte.is_ascii_digit())
        && matches!(&number[..2], "10" | "11" | "12")
}

fn rocm_agent_names(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|line| line.trim().strip_prefix("Name:"))
        .map(str::trim)
        .filter(|name| name.starts_with("gfx"))
        .map(str::to_owned)
        .collect()
}

#[test]
fn rocm_probe_uses_concrete_agent_names() {
    let output = "  Name: AMD Ryzen CPU\n\
                  Name: gfx1100\n\
                  Marketing Name: AMD Radeon Graphics\n\
                  Name: amdgcn-amd-amdhsa--gfx1100\n\
                  Name: amdgcn-amd-amdhsa--gfx11-generic\n";
    assert_eq!(rocm_agent_names(output), ["gfx1100"]);
    for architecture in ["gfx1030", "gfx1100", "gfx1200", "gfx90a", "gfx942", "gfx11"] {
        assert_eq!(
            rocm_agent_names(&format!("Name: {architecture}")),
            [architecture]
        );
        assert_eq!(
            wave32_rdna_arch(architecture),
            matches!(architecture, "gfx1030" | "gfx1100" | "gfx1200")
        );
    }
    assert!(rocm_agent_names("Name: amdgcn-amd-amdhsa--gfx11-generic").is_empty());
}

fn rocm_architectures() -> Vec<String> {
    println!("cargo:rerun-if-env-changed=ROCM_ARCH_LIST");
    let value = match env::var("ROCM_ARCH_LIST") {
        Ok(value) => Some(value),
        Err(env::VarError::NotPresent) => None,
        Err(error) => panic!("ROCM_ARCH_LIST: {error}"),
    };
    let values = if let Some(value) = value {
        value
            .split([',', ' ', ';'])
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
            .collect::<Vec<_>>()
    } else {
        let output = Command::new("rocminfo")
            .output()
            .expect("cannot query ROCm architectures; set ROCM_ARCH_LIST");
        assert!(
            output.status.success(),
            "rocminfo architecture query failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text =
            String::from_utf8(output.stdout).expect("rocminfo returned non-UTF8 architectures");
        rocm_agent_names(&text)
    };
    assert!(
        !values.is_empty(),
        "no ROCm gfx architecture found; set ROCM_ARCH_LIST"
    );
    let mut archs = Vec::new();
    for arch in values {
        assert!(
            wave32_rdna_arch(&arch),
            "unsupported ROCm architecture {arch}: wave32 RDNA gfx10xx/gfx11xx/gfx12xx required"
        );
        if !archs.contains(&arch) {
            archs.push(arch);
        }
    }
    println!("cargo:warning=ROCm architectures={archs:?} wave32 RDNA only");
    archs
}

struct RocmJob {
    file: PathBuf,
    module: String,
    arch: String,
    fp_contract: Option<&'static str>,
    defines: &'static [&'static str],
    filename: String,
    hsaco: PathBuf,
    key: String,
}

const ROCM_BASE_FLAGS: &[&str] = &["--genco", "-O3", "--std=c++17", "-mno-wavefrontsize64"];

const HIP_ABI_FLAGS: &[&str] = &[
    "-D__HIP_PLATFORM_AMD__",
    "-x",
    "c++",
    "-std=c++17",
    "-O2",
    "-fPIC",
    "-c",
];

fn validate_hsaco(hsaco: &Path, file: &Path, arch: &str) -> Result<(), String> {
    let bytes = fs::read(hsaco)
        .map_err(|e| format!("cannot read ROCm code object {}: {e}", hsaco.display()))?;
    if !bytes.starts_with(b"__CLANG_OFFLOAD_BUNDLE__") {
        return Err(format!(
            "invalid ROCm offload bundle for {} {arch}",
            file.display()
        ));
    }
    let text = String::from_utf8_lossy(&bytes);
    let target = format!("hipv4-amdgcn-amd-amdhsa--{arch}");
    if !text.contains(&target) {
        return Err(format!(
            "ROCm code object for {} {arch} lacks target {target}",
            file.display()
        ));
    }
    Ok(())
}

fn build_rocm(repo_root: &Path, out: &Path) {
    println!("cargo:rerun-if-changed=src/build_cache.rs");
    println!("cargo:rerun-if-env-changed=HIP_HOME");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rerun-if-env-changed=PATH");
    let hipcc_env_digest = digest_env_vars(&["HIPCC_COMPILE_FLAGS_APPEND", "HIP_CLANG_PATH"]);
    let cache_dir = resolve_kernel_cache(out);
    let hipcc = if let Some(home) = env::var_os("HIP_HOME") {
        PathBuf::from(home).join("bin/hipcc")
    } else if let Some(home) = env::var_os("ROCM_PATH") {
        PathBuf::from(home).join("bin/hipcc")
    } else {
        env::split_paths(&env::var_os("PATH").expect("PATH is missing"))
            .map(|p| p.join("hipcc"))
            .find(|p| p.is_file())
            .expect("hipcc is missing: set HIP_HOME, ROCM_PATH or PATH")
    };
    let hipcc = hipcc.canonicalize().expect("cannot resolve hipcc path");
    let version = Command::new(&hipcc)
        .arg("--version")
        .output()
        .expect("cannot execute hipcc");
    assert!(version.status.success(), "hipcc --version failed");
    let hipcc_version = String::from_utf8_lossy(&version.stdout).into_owned();
    println!(
        "cargo:warning=hipcc={} {}",
        hipcc.display(),
        hipcc_version.replace('\n', " | ")
    );

    let archs = rocm_architectures();
    let temp = out.join("hipcc-tmp");
    fs::create_dir_all(&temp).expect("cannot create hipcc temporary directory");
    let kernel_inc = [Path::new("kernels")];
    let mut seen_deps = BTreeSet::new();
    let mut jobs = Vec::new();
    for name in ROCM_KERNELS {
        let variants: &[(&str, &[&str])] = if name.starts_with("gdn/") {
            &[
                ("", &[]),
                ("_h32", &["-DGDN_HEADS=32"]),
                ("_per_channel", &["-DGDN_HEADS=64", "-DGDN_KHEADS=64"]),
            ]
        } else if *name == "tcmqa_d256" {
            &[
                ("", &[]),
                (
                    "_q16_kv2",
                    &["-DATTENTION_Q_HEADS=16", "-DATTENTION_KV_HEADS=2"],
                ),
                (
                    "_q16_kv4",
                    &["-DATTENTION_Q_HEADS=16", "-DATTENTION_KV_HEADS=4"],
                ),
                (
                    "_q8_kv2",
                    &[
                        "-DATTENTION_Q_HEADS=8",
                        "-DATTENTION_KV_HEADS=2",
                        "-DATTENTION_ROTARY_DIM=256",
                    ],
                ),
            ]
        } else {
            &[("", &[])]
        };
        let file = PathBuf::from(format!("kernels/{name}.cu"));
        assert!(
            file.is_file(),
            "ROCm allowlist kernel missing: {}",
            file.display()
        );
        let mut tu_hasher = build_cache::Hasher::new();
        let deps =
            build_cache::hash_translation_unit(&mut tu_hasher, repo_root, &file, &kernel_inc)
                .unwrap_or_else(|e| panic!("cannot hash ROCm kernel {}: {e}", file.display()));
        seen_deps.extend(deps);
        let tu_digest = tu_hasher.finish_hex();
        let fp_contract = match *name {
            "mhc" | "mhc_mixes_rows" | "latent_compress" | "latent_window_attention" => {
                Some("-ffp-contract=off")
            }
            // Standard contraction preserves explicit BF16 rounding boundaries between multiply and add.
            "norm" | "modulate" => Some("-ffp-contract=on"),
            _ => None,
        };
        for (suffix, defines) in variants {
            for arch in &archs {
                if matches!(
                    *name,
                    "gemm_skinny"
                        | "tcmqa"
                        | "tcmqa_d256"
                        | "markov"
                        | "fp8_linear"
                        | "convrot"
                        | "moe_prefill"
                        | "vision_attn"
                ) && !arch.starts_with("gfx11")
                {
                    continue;
                }
                let filename = format!("{}{suffix}_{arch}.hsaco", name.replace('/', "_"));
                let hsaco = out.join(&filename);
                let mut h = build_cache::Hasher::new();
                h.update_str(build_cache::CACHE_SCHEMA);
                h.update_str("rocm");
                h.update_str(env::consts::OS);
                h.update_str(env::consts::ARCH);
                h.update_str(&hipcc_version);
                h.update_str(&hipcc_env_digest);
                for flag in ROCM_BASE_FLAGS {
                    h.update_str(flag);
                }
                h.update_str(fp_contract.unwrap_or(""));
                for def in *defines {
                    h.update_str(def);
                }
                h.update_str(arch);
                h.update_str(&tu_digest);
                jobs.push(RocmJob {
                    file: file.clone(),
                    module: format!("{name}{suffix}"),
                    arch: arch.clone(),
                    fp_contract,
                    defines,
                    filename,
                    hsaco,
                    key: h.finish_hex(),
                });
            }
        }
    }
    for dep in seen_deps {
        println!("cargo:rerun-if-changed={dep}");
    }

    let workers = build_workers(jobs.len());
    for worker_id in 0..workers {
        fs::create_dir_all(temp.join(format!("w{worker_id}")))
            .expect("cannot create hipcc worker temporary directory");
    }
    let hits = AtomicUsize::new(0);
    let compiled = AtomicUsize::new(0);
    build_cache::run_parallel(&jobs, workers, |worker_id, job| {
        if let Some(dir) = cache_dir.as_deref()
            && build_cache::try_load(
                dir,
                &job.key,
                "hsaco",
                build_cache::ArtifactKind::Hsaco,
                &job.hsaco,
            )
            .map_err(|e| format!("ROCm cache load {} {}: {e}", job.file.display(), job.arch))?
        {
            validate_hsaco(&job.hsaco, &job.file, &job.arch)?;
            hits.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        let worker_tmp = temp.join(format!("w{worker_id}"));
        let result = Command::new(&hipcc)
            .env("TMPDIR", &worker_tmp)
            .args(ROCM_BASE_FLAGS)
            .args(job.fp_contract)
            .args(job.defines)
            .arg(format!("--offload-arch={}", job.arch))
            .arg(&job.file)
            .arg("-o")
            .arg(&job.hsaco)
            .output()
            .map_err(|e| format!("cannot compile ROCm kernel {}: {e}", job.file.display()))?;
        if !result.status.success() {
            return Err(format!(
                "hipcc failed for {} {}:\n{}\n{}",
                job.file.display(),
                job.arch,
                String::from_utf8_lossy(&result.stdout),
                String::from_utf8_lossy(&result.stderr)
            ));
        }
        validate_hsaco(&job.hsaco, &job.file, &job.arch)?;
        if let Some(dir) = cache_dir.as_deref() {
            build_cache::store_atomic(
                dir,
                &job.key,
                "hsaco",
                build_cache::ArtifactKind::Hsaco,
                &job.hsaco,
            )
            .map_err(|e| format!("ROCm cache store {} {}: {e}", job.file.display(), job.arch))?;
        }
        compiled.fetch_add(1, Ordering::Relaxed);
        Ok(())
    })
    .unwrap_or_else(|e| panic!("{e}"));

    println!(
        "cargo:warning=ROCm hsacos: total={} cache_hits={} compiled={} workers={}",
        jobs.len(),
        hits.load(Ordering::Relaxed),
        compiled.load(Ordering::Relaxed),
        workers
    );
    let mut index = format!(
        "pub const ARCHES: &[&str] = &{archs:?};\npub fn hsaco(name: &str, gfx: &str) -> Option<&'static [u8]> {{\nmatch (name, gfx) {{\n"
    );
    for job in &jobs {
        index.push_str(&format!(
            "({:?}, {:?}) => Some(include_bytes!(concat!(env!(\"OUT_DIR\"), \"/\", {:?}))),\n",
            job.module, job.arch, job.filename
        ));
    }
    index.push_str("_ => None,\n}\n}\n");
    fs::write(out.join("kernels.rs"), index).expect("cannot write hsaco index");

    let bridge = "src/backend/hip_properties_lt.cpp";
    let prefix = hipcc
        .parent()
        .and_then(|p| p.parent())
        .expect("hipcc installation prefix missing");
    println!("cargo:rerun-if-changed={bridge}");
    let preprocessed = Command::new(&hipcc)
        .env("TMPDIR", &temp)
        .args(["-I"])
        .arg(prefix.join("include"))
        .args([
            "-D__HIP_PLATFORM_AMD__",
            "-x",
            "c++",
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-E",
            "-P",
            bridge,
        ])
        .output()
        .expect("cannot preprocess HIP properties/Lt ABI bridge");
    assert!(
        preprocessed.status.success(),
        "HIP ABI bridge preprocessing failed: {}",
        String::from_utf8_lossy(&preprocessed.stderr)
    );
    let mut abi_hasher = build_cache::Hasher::new();
    abi_hasher.update_str(build_cache::CACHE_SCHEMA);
    abi_hasher.update_str("hip_abi");
    abi_hasher.update_str(env::consts::OS);
    abi_hasher.update_str(env::consts::ARCH);
    abi_hasher.update_str(&hipcc_version);
    abi_hasher.update_str(&hipcc_env_digest);
    for flag in HIP_ABI_FLAGS {
        abi_hasher.update_str(flag);
    }
    abi_hasher.update_framed(&preprocessed.stdout);
    let abi_key = abi_hasher.finish_hex();
    let archive = out.join("libff_hip_abi.a");
    let abi_hit = cache_dir
        .as_deref()
        .map(|dir| {
            build_cache::try_load(
                dir,
                &abi_key,
                "a",
                build_cache::ArtifactKind::Archive,
                &archive,
            )
            .expect("HIP ABI cache load failed")
        })
        .unwrap_or(false);
    if !abi_hit {
        let object = out.join("hip_properties_lt.o");
        let result = Command::new(&hipcc)
            .env("TMPDIR", &temp)
            .args(["-I"])
            .arg(prefix.join("include"))
            .args(HIP_ABI_FLAGS)
            .arg(bridge)
            .arg("-o")
            .arg(&object)
            .output()
            .expect("cannot compile HIP properties/Lt ABI bridge");
        assert!(
            result.status.success(),
            "HIP ABI bridge compilation failed: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        let result = Command::new("ar")
            .arg("crs")
            .arg(&archive)
            .arg(&object)
            .output()
            .expect("cannot archive HIP ABI bridge");
        assert!(
            result.status.success(),
            "HIP ABI bridge archive failed: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        if let Some(dir) = cache_dir.as_deref() {
            build_cache::store_atomic(
                dir,
                &abi_key,
                "a",
                build_cache::ArtifactKind::Archive,
                &archive,
            )
            .expect("HIP ABI cache store failed");
        }
    }
    println!("cargo:warning=HIP ABI archive: cache_hit={abi_hit}");
    println!(
        "cargo:rustc-link-search=native={}",
        prefix.join("lib").display()
    );
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=ff_hip_abi");
    for library in ["amdhip64", "hipblas", "hipblaslt", "stdc++"] {
        println!("cargo:rustc-link-lib=dylib={library}");
    }
}

struct CudaJob {
    file: PathBuf,
    name: String,
    sm: u32,
    arch_flag: String,
    defines: &'static [&'static str],
    filename: String,
    cubin: PathBuf,
    cfg_test: bool,
    key: String,
}

const CUDA_BASE_FLAGS: &[&str] = &["--cubin", "--threads=1", "-O3", "--std=c++17"];

const FA2_ABSENT_FLAGS: &[&str] = &["--lib", "--threads=1", "-O3", "--std=c++17"];

const FA2_FLAGS: &[&str] = &[
    "--lib",
    "-O3",
    "--std=c++17",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    "-Xcompiler=-fPIC",
    "--use_fast_math",
    "-DFLASHATTENTION_DISABLE_DROPOUT",
    "-DFLASHATTENTION_DISABLE_ALIBI",
    "-DFLASHATTENTION_DISABLE_UNEVEN_K",
    "-DFLASHATTENTION_DISABLE_SOFTCAP",
    "-Ithird_party/cutlass/include",
];

struct NvccInfo {
    exe: PathBuf,
    version: String,
    env_digest: String,
}

fn cuda_job_key(nvcc: &NvccInfo, arch_flag: &str, defines: &[&str], tu_digest: &str) -> String {
    let mut h = build_cache::Hasher::new();
    h.update_str(build_cache::CACHE_SCHEMA);
    h.update_str("cuda");
    h.update_str(env::consts::OS);
    h.update_str(env::consts::ARCH);
    h.update_str(&nvcc.version);
    h.update_str(&nvcc.env_digest);
    for flag in CUDA_BASE_FLAGS {
        h.update_str(flag);
    }
    for def in defines {
        h.update_str(def);
    }
    h.update_str(arch_flag);
    h.update_str(tu_digest);
    h.finish_hex()
}

fn build_fa2(
    repo_root: &Path,
    out: &Path,
    nvcc: &NvccInfo,
    temp: &Path,
    archs: &[u32],
    cache_dir: Option<&Path>,
) {
    println!("cargo:rerun-if-changed=third_party/flash-attention/adapter.cu");
    println!("cargo:rerun-if-changed=third_party/flash-attention/src");
    println!("cargo:rerun-if-changed=third_party/cutlass/include");
    let archive = out.join("libff_fa2.a");
    let fa_archs: Vec<u32> = archs.iter().copied().filter(|sm| *sm >= 80).collect();
    let host_cxx = host_cxx_version();

    let mut fa_hasher = build_cache::Hasher::new();
    fa_hasher.update_str(build_cache::CACHE_SCHEMA);
    fa_hasher.update_str("fa2");
    fa_hasher.update_str(env::consts::OS);
    fa_hasher.update_str(env::consts::ARCH);
    fa_hasher.update_str(&nvcc.version);
    fa_hasher.update_str(&nvcc.env_digest);
    fa_hasher.update_str(&host_cxx);
    for sm in &fa_archs {
        fa_hasher.update_str(&sm.to_string());
    }
    if fa_archs.is_empty() {
        fa_hasher.update_str("absent");
        for flag in FA2_ABSENT_FLAGS {
            fa_hasher.update_str(flag);
        }
        fa_hasher.update_str(FA2_ABSENT_CU);
    } else {
        fa_hasher.update_str("present");
        for flag in FA2_FLAGS {
            fa_hasher.update_str(flag);
        }
        let adapter =
            fs::read("third_party/flash-attention/adapter.cu").expect("cannot read FA2 adapter.cu");
        fa_hasher.update_str("third_party/flash-attention/adapter.cu");
        fa_hasher.update_framed(&adapter);
        build_cache::hash_directory_tree(
            &mut fa_hasher,
            repo_root,
            Path::new("third_party/flash-attention/src"),
            &[],
        )
        .expect("cannot hash FA2 src");
        build_cache::hash_directory_tree(
            &mut fa_hasher,
            repo_root,
            Path::new("third_party/cutlass/include"),
            &[],
        )
        .expect("cannot hash cutlass headers");
    }
    let fa_key = fa_hasher.finish_hex();

    let fa_hit = cache_dir
        .map(|dir| {
            build_cache::try_load(
                dir,
                &fa_key,
                "a",
                build_cache::ArtifactKind::Archive,
                &archive,
            )
            .expect("FA2 cache load failed")
        })
        .unwrap_or(false);

    if fa_archs.is_empty() {
        println!("cargo:warning=FA2 has no sm80+ architecture; calls return an error");
    }
    if !fa_hit {
        let mut command = Command::new(&nvcc.exe);
        command.env("TMPDIR", temp);
        if fa_archs.is_empty() {
            let stub = out.join("ff_fa2_absent.cu");
            fs::write(&stub, FA2_ABSENT_CU).expect("cannot write the FA2 stub");
            command.args(FA2_ABSENT_FLAGS).arg(&stub);
        } else {
            let threads = build_workers(fa_archs.len());
            command.args(FA2_FLAGS).arg(format!("--threads={threads}"));
            for sm in &fa_archs {
                command
                    .arg("--generate-code")
                    .arg(format!("arch=compute_{sm},code=sm_{sm}"));
            }
            command.arg("third_party/flash-attention/adapter.cu");
        }
        let result = command
            .arg("-o")
            .arg(&archive)
            .output()
            .expect("cannot compile FA2");
        assert!(
            result.status.success(),
            "FA2 nvcc failed:\n{}\n{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        if let Some(dir) = cache_dir {
            build_cache::store_atomic(
                dir,
                &fa_key,
                "a",
                build_cache::ArtifactKind::Archive,
                &archive,
            )
            .expect("FA2 cache store failed");
        }
    }
    println!("cargo:warning=FA2 archive: cache_hit={fa_hit} archs={fa_archs:?}");
}

fn main() {
    let repo_root =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR missing"));
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR missing"));
    for (header, prefix, names, ty, output) in [
        (
            "kernels/gdn/gdn_cw_p1_layout.h",
            "GDN_CW_P1_",
            &["S4_BYTES", "S8_BYTES", "S16_BYTES"][..],
            "u32",
            "gdn_cw_p1_shared.rs",
        ),
        (
            "kernels/kv_cache.cuh",
            "KV_",
            &["SINK_TOKENS", "RECENT_TOKENS", "GROUP_TOKENS"][..],
            "usize",
            "kv_geometry.rs",
        ),
    ] {
        println!("cargo:rerun-if-changed={header}");
        let text = fs::read_to_string(header).expect("read kernel constants header");
        let mut constants = String::new();
        for name in names {
            let prefix = format!("#define {prefix}{name} ");
            let value = text
                .lines()
                .find_map(|line| line.strip_prefix(&prefix))
                .and_then(|rest| rest.split_whitespace().next())
                .expect("missing kernel constant")
                .parse::<u32>()
                .expect("numeric kernel constant");
            assert!(value <= 101_376);
            constants.push_str(&format!("pub const {name}: {ty} = {value};\n"));
        }
        if output == "kv_geometry.rs" {
            constants
                .push_str("pub const TENTATIVE_TOKENS: usize = crate::mtp::MAX_VERIFY_ROWS;\n");
        }
        fs::write(out.join(output), constants).expect("write kernel constants");
    }

    let p2_header = "kernels/gdn/gdn_cw_p2_layout.h";
    println!("cargo:rerun-if-changed={p2_header}");
    let text = fs::read_to_string(p2_header).expect("read chunkwise P2 layout header");
    let mut cw = String::new();
    for (name, optin) in [("SMEM", true), ("SLOT", false), ("KEY_SLOT", false)] {
        let prefix = format!("#define GDN_CW_P2_{name}_BYTES ");
        let value = text
            .lines()
            .find_map(|line| line.strip_prefix(&prefix))
            .and_then(|rest| rest.split_whitespace().next())
            .expect("missing chunkwise P2 layout constant")
            .parse::<u64>()
            .expect("numeric chunkwise P2 size");
        if optin {
            assert!(value <= 101_376);
        }
        cw.push_str(&format!("pub const {name}_BYTES: u64 = {value};\n"));
    }
    fs::write(out.join("gdn_cw_p2_shared.rs"), cw).expect("write chunkwise P2 constants");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_CUDA");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_ROCM");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_TPU");
    let cuda = env::var_os("CARGO_FEATURE_CUDA").is_some();
    let rocm = env::var_os("CARGO_FEATURE_ROCM").is_some();
    let tpu = env::var_os("CARGO_FEATURE_TPU").is_some();
    assert!(
        usize::from(cuda) + usize::from(rocm) + usize::from(tpu) <= 1,
        "features `cuda`, `rocm`, and `tpu` are mutually exclusive"
    );
    if rocm {
        build_rocm(&repo_root, &out);
        return;
    }
    if tpu || !cuda {
        return;
    }
    println!("cargo:rerun-if-changed=src/build_arch.rs");
    println!("cargo:rerun-if-changed=src/build_cache.rs");
    let cache_dir = resolve_kernel_cache(&out);
    let archs = architectures();
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=PATH");
    let nvcc = if let Some(home) = env::var_os("CUDA_HOME") {
        PathBuf::from(home).join("bin/nvcc")
    } else {
        env::split_paths(&env::var_os("PATH").expect("PATH is missing"))
            .map(|p| p.join("nvcc"))
            .find(|p| p.is_file())
            .expect("nvcc is missing: set CUDA_HOME or PATH")
    };
    let nvcc_exe = nvcc.canonicalize().expect("cannot resolve nvcc path");
    let version = Command::new(&nvcc_exe)
        .arg("--version")
        .output()
        .expect("cannot execute nvcc");
    assert!(version.status.success(), "nvcc --version failed");
    let nvcc_version = String::from_utf8_lossy(&version.stdout).into_owned();
    let nvcc_env_digest =
        digest_env_vars(&["NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "NVCC_CCBIN"]);
    println!(
        "cargo:warning=nvcc={} {}",
        nvcc_exe.display(),
        nvcc_version.replace('\n', " | ")
    );
    let nvcc_info = NvccInfo {
        exe: nvcc_exe,
        version: nvcc_version,
        env_digest: nvcc_env_digest,
    };
    let temp = out.join("nvcc-tmp");
    fs::create_dir_all(&temp).expect("cannot create nvcc temporary directory");
    fn collect(dir: &Path, files: &mut Vec<PathBuf>, dirs: &mut Vec<PathBuf>) {
        for item in fs::read_dir(dir).expect("cannot read kernel directory") {
            let item = item.expect("cannot read kernel entry");
            let kind = item.file_type().expect("cannot read kernel type");
            assert!(!kind.is_symlink(), "kernel symlinks are unsupported");
            if kind.is_dir() {
                dirs.push(item.path());
                collect(&item.path(), files, dirs);
            } else if item.path().extension().is_some_and(|e| e == "cu") {
                files.push(item.path());
            }
        }
    }
    let mut files = Vec::new();
    let mut subdirs = Vec::new();
    collect(Path::new("kernels"), &mut files, &mut subdirs);
    subdirs.sort();
    for dir in subdirs {
        println!("cargo:rerun-if-changed={}", dir.display());
    }
    files.sort();
    let kernel_inc = [Path::new("kernels")];
    let mut seen_deps = BTreeSet::new();
    let mut jobs = Vec::new();
    for file in files {
        let mut tu_hasher = build_cache::Hasher::new();
        let deps =
            build_cache::hash_translation_unit(&mut tu_hasher, &repo_root, &file, &kernel_inc)
                .unwrap_or_else(|e| panic!("cannot hash CUDA kernel {}: {e}", file.display()));
        seen_deps.extend(deps);
        let tu_digest = tu_hasher.finish_hex();

        let name = file
            .strip_prefix("kernels")
            .expect("invalid kernel path")
            .with_extension("");
        let name = name
            .to_str()
            .expect("invalid kernel filename")
            .replace('\\', "/");
        let variants: &[(&str, &[&str])] = if name == "gdn/gdn_cw_p2" {
            &[
                ("", &[]),
                ("_h32", &["-DGDN_HEADS=32"]),
                ("_per_channel", &["-DGDN_HEADS=64", "-DGDN_KHEADS=64"]),
                ("_compact", &["-DGDN_COMPACT_QK=1"]),
            ]
        } else if name.starts_with("gdn/") {
            &[
                ("", &[]),
                ("_h32", &["-DGDN_HEADS=32"]),
                ("_per_channel", &["-DGDN_HEADS=64", "-DGDN_KHEADS=64"]),
            ]
        } else if name == "tcmqa" {
            &[("", &[]), ("_native_half", &["-DTCMQA_NATIVE_HALF"])]
        } else if name == "tcmqa_d256" {
            &[
                ("", &[]),
                (
                    "_q16_kv2",
                    &["-DATTENTION_Q_HEADS=16", "-DATTENTION_KV_HEADS=2"],
                ),
                (
                    "_q16_kv4",
                    &["-DATTENTION_Q_HEADS=16", "-DATTENTION_KV_HEADS=4"],
                ),
                (
                    "_q8_kv2",
                    &[
                        "-DATTENTION_Q_HEADS=8",
                        "-DATTENTION_KV_HEADS=2",
                        "-DATTENTION_ROTARY_DIM=256",
                    ],
                ),
            ]
        } else {
            &[("", &[])]
        };
        for (suffix, defines) in variants {
            let name = format!("{name}{suffix}");
            for &sm in &archs {
                if *suffix == "_native_half" && sm != 75 {
                    continue;
                }
                let arch_specific = if name.ends_with("_sm90") {
                    Some(90)
                } else if name.ends_with("_sm120") {
                    Some(120)
                } else {
                    None
                };
                if arch_specific.is_some_and(|target| sm != target) {
                    continue;
                }
                let arch_flag = if arch_specific.is_some() {
                    format!("-arch=sm_{sm}a")
                } else {
                    format!("-arch=sm_{sm}")
                };
                let filename = format!("{name}_sm{sm}.cubin");
                let cubin = out.join(&filename);
                fs::create_dir_all(cubin.parent().expect("cubin has no parent"))
                    .expect("cannot create cubin directory");
                let key = cuda_job_key(&nvcc_info, &arch_flag, defines, &tu_digest);
                jobs.push(CudaJob {
                    file: file.clone(),
                    name: name.clone(),
                    sm,
                    arch_flag,
                    defines,
                    filename,
                    cubin,
                    cfg_test: false,
                    key,
                });
                if name == "gemm_skinny" {
                    let fp16_filename = format!("gemm_skinny_fp16_sm{sm}.cubin");
                    let fp16 = out.join(&fp16_filename);
                    let fp16_arch = format!("-arch=sm_{sm}");
                    const FP16_DEFINES: &[&str] = &["-DFF_FP16_GEMM_BODY"];
                    let fp16_key = cuda_job_key(&nvcc_info, &fp16_arch, FP16_DEFINES, &tu_digest);
                    jobs.push(CudaJob {
                        file: file.clone(),
                        name: "gemm_skinny_fp16".into(),
                        sm,
                        arch_flag: fp16_arch,
                        defines: FP16_DEFINES,
                        filename: fp16_filename,
                        cubin: fp16,
                        cfg_test: true,
                        key: fp16_key,
                    });
                }
            }
        }
    }
    for dep in seen_deps {
        println!("cargo:rerun-if-changed={dep}");
    }

    let workers = build_workers(jobs.len());
    for worker_id in 0..workers {
        fs::create_dir_all(temp.join(format!("w{worker_id}")))
            .expect("cannot create nvcc worker temporary directory");
    }
    let hits = AtomicUsize::new(0);
    let compiled = AtomicUsize::new(0);
    build_cache::run_parallel(&jobs, workers, |worker_id, job| {
        if let Some(dir) = cache_dir.as_deref()
            && build_cache::try_load(
                dir,
                &job.key,
                "cubin",
                build_cache::ArtifactKind::Cubin,
                &job.cubin,
            )
            .map_err(|e| format!("CUDA cache load {} sm_{}: {e}", job.file.display(), job.sm))?
        {
            hits.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        let worker_tmp = temp.join(format!("w{worker_id}"));
        let result = Command::new(&nvcc_info.exe)
            .env("TMPDIR", &worker_tmp)
            .args(CUDA_BASE_FLAGS)
            .args(job.defines)
            .arg(&job.arch_flag)
            .arg(&job.file)
            .arg("-o")
            .arg(&job.cubin)
            .output()
            .map_err(|e| format!("cannot compile CUDA kernel {}: {e}", job.file.display()))?;
        if !result.status.success() {
            return Err(format!(
                "nvcc failed for {} sm_{}:\n{}\n{}",
                job.file.display(),
                job.sm,
                String::from_utf8_lossy(&result.stdout),
                String::from_utf8_lossy(&result.stderr)
            ));
        }
        if let Some(dir) = cache_dir.as_deref() {
            build_cache::store_atomic(
                dir,
                &job.key,
                "cubin",
                build_cache::ArtifactKind::Cubin,
                &job.cubin,
            )
            .map_err(|e| format!("CUDA cache store {} sm_{}: {e}", job.file.display(), job.sm))?;
        }
        compiled.fetch_add(1, Ordering::Relaxed);
        Ok(())
    })
    .unwrap_or_else(|e| panic!("{e}"));

    println!(
        "cargo:warning=CUDA cubins: total={} cache_hits={} compiled={} workers={}",
        jobs.len(),
        hits.load(Ordering::Relaxed),
        compiled.load(Ordering::Relaxed),
        workers
    );
    let mut index = format!(
        "pub const ARCHES: &[u32] = &{archs:?};\npub fn cubin(name: &str, sm: u32) -> Option<&'static [u8]> {{\nmatch (name, sm) {{\n"
    );
    for job in &jobs {
        let attr = if job.cfg_test { "#[cfg(test)] " } else { "" };
        index.push_str(&format!(
            "{attr}({:?}, {}) => Some(include_bytes!(concat!(env!(\"OUT_DIR\"), \"/\", {:?}))),\n",
            job.name, job.sm, job.filename
        ));
    }
    compile_device(
        &repo_root,
        &out,
        &nvcc_info.exe,
        &archs,
        cache_dir.as_deref(),
        &mut index,
    );
    index.push_str("_ => None,\n}\n}\n");
    fs::write(out.join("kernels.rs"), index).expect("cannot write cubin index");
    build_fa2(
        &repo_root,
        &out,
        &nvcc_info,
        &temp,
        &archs,
        cache_dir.as_deref(),
    );
    let home = nvcc_info
        .exe
        .parent()
        .and_then(|p| p.parent())
        .expect("nvcc toolkit directory missing");
    let lib = [home.join("lib64"), home.join("targets/x86_64-linux/lib")]
        .into_iter()
        .find(|p| p.join("libcudart_static.a").is_file())
        .expect("CUDA static runtime library missing");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=static=ff_fa2");
    println!("cargo:rustc-link-lib=static=cudart_static");
    for name in ["stdc++", "dl", "rt", "pthread"] {
        println!("cargo:rustc-link-lib={name}");
    }
}
