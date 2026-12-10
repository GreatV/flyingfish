use std::{
    collections::BTreeSet,
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

#[path = "src/tools/build_arch.rs"]
mod build_arch;
#[path = "src/tools/build_cache/mod.rs"]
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

const SM80_LB3: &[&str] = &[
    "attention_prefill_d128",
    "attention_prefill_d128_bidirectional",
    "attention_prefill_d128_bidirectional_rows",
    "attention_prefill_d128_prefix",
    "attention_prefill_d128_window",
    "attention_prefill_d72_bidirectional",
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum CudaArchFilter {
    Any,
    Exact(u32),
    Accel(u32),
}

impl CudaArchFilter {
    fn flag(self, sm: u32) -> Option<String> {
        match self {
            Self::Any => Some(format!("-arch=sm_{sm}")),
            Self::Exact(target) => (sm == target).then(|| format!("-arch=sm_{sm}")),
            Self::Accel(120) if sm == 121 => Some("-arch=sm_121f".to_owned()),
            Self::Accel(target) => (sm == target).then(|| format!("-arch=sm_{sm}a")),
        }
    }
}

fn cuda_arch_flag(module: &KernelModule, variant: CudaArchFilter, sm: u32) -> Option<String> {
    if module.name == "nvfp4_linear_stripe" && variant == CudaArchFilter::Any {
        return match sm {
            80 => Some("-arch=sm_80".to_owned()),
            120 | 121 => Some(format!("--generate-code=arch=compute_89,code=sm_{sm}")),
            _ => None,
        };
    }
    match (module.cuda_arch, variant) {
        (CudaArchFilter::Any, v) => v.flag(sm),
        (m, CudaArchFilter::Any) => m.flag(sm),
        (m, v) if m == v => m.flag(sm),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RocmArchFilter {
    None,
    Any,
    Gfx11,
}

impl RocmArchFilter {
    fn matches(self, arch: &str) -> bool {
        match self {
            Self::None => false,
            Self::Any => true,
            Self::Gfx11 => arch.starts_with("gfx11"),
        }
    }
}

struct KernelVariant {
    suffix: &'static str,
    defines: &'static [&'static str],
    cuda_arch: CudaArchFilter,
    rocm: bool,
    cfg_test: bool,
}

struct KernelModule {
    name: &'static str,
    source: &'static str,
    variants: &'static [KernelVariant],
    cuda_arch: CudaArchFilter,
    rocm_arch: RocmArchFilter,
    rocm_fp_contract: Option<&'static str>,
}

impl KernelModule {
    const fn cuda_rocm(name: &'static str) -> Self {
        Self {
            name,
            source: name,
            variants: DEFAULT_VARIANTS,
            cuda_arch: CudaArchFilter::Any,
            rocm_arch: RocmArchFilter::Any,
            rocm_fp_contract: None,
        }
    }

    const fn cuda_rocm_gfx11(name: &'static str) -> Self {
        Self {
            rocm_arch: RocmArchFilter::Gfx11,
            ..Self::cuda_rocm(name)
        }
    }

    const fn cuda_only(name: &'static str) -> Self {
        Self {
            rocm_arch: RocmArchFilter::None,
            ..Self::cuda_rocm(name)
        }
    }

    const fn cuda_accel(name: &'static str, sm: u32) -> Self {
        Self {
            cuda_arch: CudaArchFilter::Accel(sm),
            ..Self::cuda_only(name)
        }
    }

    const fn at(mut self, source: &'static str) -> Self {
        self.source = source;
        self
    }

    const fn with_variants(mut self, variants: &'static [KernelVariant]) -> Self {
        self.variants = variants;
        self
    }

    const fn with_rocm_fp_contract(mut self, flag: &'static str) -> Self {
        self.rocm_fp_contract = Some(flag);
        self
    }
}

const fn variant(
    suffix: &'static str,
    defines: &'static [&'static str],
    cuda_arch: CudaArchFilter,
    rocm: bool,
    cfg_test: bool,
) -> KernelVariant {
    KernelVariant {
        suffix,
        defines,
        cuda_arch,
        rocm,
        cfg_test,
    }
}

const DEFAULT_VARIANTS: &[KernelVariant] = &[variant("", &[], CudaArchFilter::Any, true, false)];

const GDN_VARIANTS: &[KernelVariant] = &[
    variant("", &[], CudaArchFilter::Any, true, false),
    variant(
        "_h32",
        &["-DGDN_HEADS=32"],
        CudaArchFilter::Any,
        true,
        false,
    ),
    variant(
        "_per_channel",
        &["-DGDN_HEADS=64", "-DGDN_KHEADS=64"],
        CudaArchFilter::Any,
        true,
        false,
    ),
];

const GDN_CW_P2_VARIANTS: &[KernelVariant] = &[
    variant("", &[], CudaArchFilter::Any, true, false),
    variant(
        "_h32",
        &["-DGDN_HEADS=32"],
        CudaArchFilter::Any,
        true,
        false,
    ),
    variant(
        "_per_channel",
        &["-DGDN_HEADS=64", "-DGDN_KHEADS=64"],
        CudaArchFilter::Any,
        true,
        false,
    ),
    variant(
        "_compact",
        &["-DGDN_COMPACT_QK=1"],
        CudaArchFilter::Any,
        false,
        false,
    ),
];

const GEMM_SKINNY_VARIANTS: &[KernelVariant] = &[
    variant("", &[], CudaArchFilter::Any, true, false),
    variant(
        "_fp16",
        &["-DFF_FP16_GEMM_BODY"],
        CudaArchFilter::Any,
        false,
        true,
    ),
];

const TCMQA_VARIANTS: &[KernelVariant] = &[
    variant("", &[], CudaArchFilter::Any, true, false),
    variant(
        "_native_half",
        &["-DTCMQA_NATIVE_HALF"],
        CudaArchFilter::Exact(75),
        false,
        false,
    ),
];

const TCMQA_D256_VARIANTS: &[KernelVariant] = &[
    variant("", &[], CudaArchFilter::Any, true, false),
    variant(
        "_q16_kv2",
        &["-DATTENTION_Q_HEADS=16", "-DATTENTION_KV_HEADS=2"],
        CudaArchFilter::Any,
        true,
        false,
    ),
    variant(
        "_q16_kv4",
        &["-DATTENTION_Q_HEADS=16", "-DATTENTION_KV_HEADS=4"],
        CudaArchFilter::Any,
        true,
        false,
    ),
    variant(
        "_q8_kv2",
        &[
            "-DATTENTION_Q_HEADS=8",
            "-DATTENTION_KV_HEADS=2",
            "-DATTENTION_ROTARY_DIM=256",
        ],
        CudaArchFilter::Any,
        true,
        false,
    ),
];

const KERNEL_MODULES: &[KernelModule] = &[
    KernelModule::cuda_rocm("act").at("elementwise/act"),
    KernelModule::cuda_rocm("add_rmsnorm_capture").at("norm/add_rmsnorm_capture"),
    KernelModule::cuda_rocm("attention").at("attention/attention"),
    KernelModule::cuda_accel("attention_sm90", 90).at("attention/attention_sm90"),
    KernelModule::cuda_only("conv3d_implicit").at("conv/conv3d_implicit"),
    KernelModule::cuda_rocm_gfx11("convrot").at("convrot/convrot"),
    KernelModule::cuda_accel("convrot_sm90", 90).at("convrot/convrot_sm90"),
    KernelModule::cuda_rocm("dsa").at("attention/dsa"),
    KernelModule::cuda_rocm("embed").at("elementwise/embed"),
    KernelModule::cuda_rocm("embed_rmsnorm").at("norm/embed_rmsnorm"),
    KernelModule::cuda_rocm("flow").at("elementwise/flow"),
    KernelModule::cuda_rocm_gfx11("fp8_linear").at("quant/fp8/fp8_linear"),
    KernelModule::cuda_accel("fp8_sm120", 120).at("quant/fp8/fp8_sm120"),
    KernelModule::cuda_accel("fp8_sm90", 90).at("quant/fp8/fp8_sm90"),
    KernelModule::cuda_rocm("gated_residual").at("elementwise/gated_residual"),
    KernelModule::cuda_rocm("gdn/gdn_chunked").with_variants(GDN_VARIANTS),
    KernelModule::cuda_only("gdn/gdn_chunkwise_p1").with_variants(GDN_VARIANTS),
    KernelModule::cuda_rocm("gdn/gdn_conv").with_variants(GDN_VARIANTS),
    KernelModule::cuda_only("gdn/gdn_cw_p2").with_variants(GDN_CW_P2_VARIANTS),
    KernelModule::cuda_rocm("gdn/gdn_prep").with_variants(GDN_VARIANTS),
    KernelModule::cuda_rocm("gdn/gdn_recurrent").with_variants(GDN_VARIANTS),
    KernelModule::cuda_rocm("gdn/gdn_rstep").with_variants(GDN_VARIANTS),
    KernelModule::cuda_rocm_gfx11("gemm_skinny")
        .at("gemm/gemm_skinny")
        .with_variants(GEMM_SKINNY_VARIANTS),
    KernelModule::cuda_only("glm_mtp").at("mtp/glm_mtp"),
    KernelModule::cuda_rocm("index_score").at("attention/index_score"),
    KernelModule::cuda_rocm("latent_compress")
        .at("attention/latent_compress")
        .with_rocm_fp_contract("-ffp-contract=off"),
    KernelModule::cuda_rocm("latent_window_attention")
        .at("attention/latent_window_attention")
        .with_rocm_fp_contract("-ffp-contract=off"),
    KernelModule::cuda_only("lowp_attention").at("attention/lowp_attention"),
    KernelModule::cuda_accel("lowp_attention_sm120", 120).at("attention/lowp_attention_sm120"),
    KernelModule::cuda_rocm_gfx11("markov").at("sampling/markov"),
    KernelModule::cuda_rocm("mhc")
        .at("mhc/mhc")
        .with_rocm_fp_contract("-ffp-contract=off"),
    KernelModule::cuda_rocm("mhc_mixes_rows")
        .at("mhc/mhc_mixes_rows")
        .with_rocm_fp_contract("-ffp-contract=off"),
    // Standard contraction preserves explicit BF16 rounding boundaries between multiply and add.
    KernelModule::cuda_rocm("modulate")
        .at("elementwise/modulate")
        .with_rocm_fp_contract("-ffp-contract=on"),
    KernelModule::cuda_rocm("moe_combine").at("moe/moe_combine"),
    KernelModule::cuda_rocm("moe_ffn").at("moe/moe_ffn"),
    KernelModule::cuda_rocm_gfx11("moe_prefill").at("moe/moe_prefill"),
    KernelModule::cuda_only("moe_prefill_bf16_rows").at("moe/moe_prefill_bf16_rows"),
    KernelModule::cuda_accel("moe_prefill_mxfp4_sm120", 120).at("moe/moe_prefill_mxfp4_sm120"),
    KernelModule::cuda_only("moe_prefill_w4a8_mma").at("moe/moe_prefill_w4a8_mma"),
    KernelModule::cuda_accel("moe_prefill_w4a8_sm90", 90).at("moe/moe_prefill_w4a8_sm90"),
    KernelModule::cuda_rocm("moe_route").at("moe/moe_route"),
    KernelModule::cuda_rocm("norm")
        .at("norm/norm")
        .with_rocm_fp_contract("-ffp-contract=on"),
    KernelModule::cuda_only("nvfp4_linear").at("quant/nvfp4/nvfp4_linear"),
    KernelModule::cuda_only("nvfp4_linear_stripe")
        .at("quant/nvfp4/nvfp4_linear_stripe")
        .with_variants(&[
            variant(
                "_tail",
                &["--entries=nvfp4_gemv_stripe_tail"],
                CudaArchFilter::Exact(89),
                false,
                false,
            ),
            variant(
                "",
                &["--entries=nvfp4_gemv_ada_stripe,nvfp4_gemv_stripe_tail"],
                CudaArchFilter::Any,
                false,
                false,
            ),
        ]),
    KernelModule::cuda_accel("nvfp4_sm90", 90).at("quant/nvfp4/nvfp4_sm90"),
    KernelModule::cuda_rocm("q38_common").at("quant/q38/q38_common"),
    KernelModule::cuda_rocm("q38_vision_io").at("vision/q38_vision_io"),
    KernelModule::cuda_rocm("q4_0_linear").at("quant/q4_0/q4_0_linear"),
    KernelModule::cuda_rocm("quantize").at("quant/quantize"),
    KernelModule::cuda_rocm("rope").at("rope/rope"),
    KernelModule::cuda_rocm("rope_kv").at("rope/rope_kv"),
    KernelModule::cuda_rocm("sample").at("sampling/sample"),
    KernelModule::cuda_rocm("speech_ops").at("speech/speech_ops"),
    KernelModule::cuda_rocm_gfx11("tcmqa")
        .at("attention/tcmqa")
        .with_variants(TCMQA_VARIANTS),
    KernelModule::cuda_rocm_gfx11("tcmqa_d256")
        .at("attention/tcmqa_d256")
        .with_variants(TCMQA_D256_VARIANTS),
    KernelModule::cuda_accel("tcmqa_sm90", 90).at("attention/tcmqa_sm90"),
    KernelModule::cuda_only("top2_rows").at("sampling/top2_rows"),
    KernelModule::cuda_rocm("topk").at("sampling/topk"),
    KernelModule::cuda_rocm("tree/meta"),
    KernelModule::cuda_rocm("tree/tree_rope_kv"),
    KernelModule::cuda_rocm_gfx11("vision_attn").at("vision/vision_attn"),
    KernelModule::cuda_accel("vision_attn_sm90", 90).at("vision/vision_attn_sm90"),
    KernelModule::cuda_rocm("vision_ops").at("vision/vision_ops"),
    KernelModule::cuda_rocm("vision_rope").at("vision/vision_rope"),
];

fn validate_kernel_modules() -> Vec<PathBuf> {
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

    let mut discovered = BTreeSet::new();
    for file in files {
        let name = file
            .strip_prefix("kernels")
            .expect("invalid kernel path")
            .with_extension("");
        let name = name
            .to_str()
            .expect("invalid kernel filename")
            .replace('\\', "/");
        discovered.insert(name);
    }

    let mut registered = BTreeSet::new();
    for module in KERNEL_MODULES {
        assert!(
            registered.insert(module.source),
            "duplicate kernel module in KERNEL_MODULES: {}",
            module.name
        );
        assert!(
            !module.variants.is_empty(),
            "kernel module has no variants: {}",
            module.name
        );
        let mut suffixes = BTreeSet::new();
        for variant in module.variants {
            assert!(
                suffixes.insert(variant.suffix),
                "duplicate variant suffix {:?} in kernel module {}",
                variant.suffix,
                module.name
            );
        }
        assert!(
            module.rocm_fp_contract.is_none() || module.rocm_arch != RocmArchFilter::None,
            "CUDA-only kernel module {} sets rocm_fp_contract",
            module.name
        );
        let file = PathBuf::from(format!("kernels/{}.cu", module.source));
        assert!(
            file.is_file(),
            "registered kernel missing: {}",
            file.display()
        );
        assert!(
            discovered.contains(module.source),
            "registered kernel not found in kernels/: {}",
            module.name
        );
    }
    for name in &discovered {
        assert!(
            registered.contains(name.as_str()),
            "unregistered kernel file kernels/{name}.cu: add it to KERNEL_MODULES in build.rs"
        );
    }
    subdirs
}

fn device_rustflags(sm: u32) -> String {
    match sm {
        ..80 => format!("-C target-cpu=sm_{sm} --cfg ff_sm75"),
        80 => format!("-C target-cpu=sm_{sm} --cfg ff_sm80"),
        86 => format!("-C target-cpu=sm_{sm} --cfg ff_sm86"),
        120 | 121 => format!("-C target-cpu=sm_{sm} --cfg ff_sm120"),
        _ => format!("-C target-cpu=sm_{sm}"),
    }
}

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

    let mut jobs = Vec::with_capacity(archs.len());
    for &sm in archs {
        let rustflags = device_rustflags(sm);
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
    println!("cargo:rerun-if-changed=src/tools/build_cache/mod.rs");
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
    println!("cargo:rerun-if-changed=kernels");
    for dir in validate_kernel_modules() {
        println!("cargo:rerun-if-changed={}", dir.display());
    }
    let temp = out.join("hipcc-tmp");
    fs::create_dir_all(&temp).expect("cannot create hipcc temporary directory");
    let kernel_inc = [Path::new("kernels")];
    let mut seen_deps = BTreeSet::new();
    let mut jobs = Vec::new();
    for module in KERNEL_MODULES {
        if module.rocm_arch == RocmArchFilter::None {
            continue;
        }
        let file = PathBuf::from(format!("kernels/{}.cu", module.source));
        let mut tu_hasher = build_cache::Hasher::new();
        let deps =
            build_cache::hash_translation_unit(&mut tu_hasher, repo_root, &file, &kernel_inc)
                .unwrap_or_else(|e| panic!("cannot hash ROCm kernel {}: {e}", file.display()));
        seen_deps.extend(deps);
        let tu_digest = tu_hasher.finish_hex();
        let fp_contract = module.rocm_fp_contract;
        for variant in module.variants {
            if !variant.rocm {
                continue;
            }
            for arch in &archs {
                if !module.rocm_arch.matches(arch) {
                    continue;
                }
                let filename = format!(
                    "{}{}_{arch}.hsaco",
                    module.name.replace('/', "_"),
                    variant.suffix
                );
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
                for def in variant.defines {
                    h.update_str(def);
                }
                h.update_str(arch);
                h.update_str(&tu_digest);
                jobs.push(RocmJob {
                    file: file.clone(),
                    module: format!("{}{}", module.name, variant.suffix),
                    arch: arch.clone(),
                    fp_contract,
                    defines: variant.defines,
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
    variant_flags: Vec<&'static str>,
    filename: String,
    cubin: PathBuf,
    cfg_test: bool,
    key: String,
}

const CUDA_BASE_FLAGS: &[&str] = &["--cubin", "--threads=1", "-O3", "--std=c++17"];

struct NvccInfo {
    exe: PathBuf,
    version: String,
    env_digest: String,
}

fn cuda_job_key(
    nvcc: &NvccInfo,
    arch_flag: &str,
    variant_flags: &[&str],
    tu_digest: &str,
) -> String {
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
    for flag in variant_flags {
        h.update_str(flag);
    }
    h.update_str(arch_flag);
    h.update_str(tu_digest);
    h.finish_hex()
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
            "kernels/common/kv_cache.cuh",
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
            constants.push_str(
                "pub const TENTATIVE_TOKENS: usize = crate::generate::mtp::MAX_VERIFY_ROWS;\n",
            );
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
    println!("cargo:rerun-if-changed=src/tools/build_arch.rs");
    println!("cargo:rerun-if-changed=src/tools/build_cache/mod.rs");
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
    for dir in validate_kernel_modules() {
        println!("cargo:rerun-if-changed={}", dir.display());
    }
    let kernel_inc = [Path::new("kernels")];
    let mut seen_deps = BTreeSet::new();
    let mut jobs = Vec::new();
    for module in KERNEL_MODULES {
        let file = PathBuf::from(format!("kernels/{}.cu", module.source));
        let mut tu_hasher = build_cache::Hasher::new();
        let deps =
            build_cache::hash_translation_unit(&mut tu_hasher, &repo_root, &file, &kernel_inc)
                .unwrap_or_else(|e| panic!("cannot hash CUDA kernel {}: {e}", file.display()));
        seen_deps.extend(deps);
        let tu_digest = tu_hasher.finish_hex();

        for variant in module.variants {
            let name = format!("{}{}", module.name, variant.suffix);
            for &sm in &archs {
                let Some(arch_flag) = cuda_arch_flag(module, variant.cuda_arch, sm) else {
                    continue;
                };
                let filename = format!("{name}_sm{sm}.cubin");
                let cubin = out.join(&filename);
                fs::create_dir_all(cubin.parent().expect("cubin has no parent"))
                    .expect("cannot create cubin directory");
                let mut variant_flags = variant.defines.to_vec();
                if sm == 121 && module.name == "moe_prefill_mxfp4_sm120" {
                    // With ptxas 13.4, -O1 keeps the M64 gate/up kernel spill-free.
                    variant_flags.push("-Xptxas=-O1");
                }
                let key = cuda_job_key(&nvcc_info, &arch_flag, &variant_flags, &tu_digest);
                jobs.push(CudaJob {
                    file: file.clone(),
                    name: name.clone(),
                    sm,
                    arch_flag,
                    variant_flags,
                    filename,
                    cubin,
                    cfg_test: variant.cfg_test,
                    key,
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
            .args(&job.variant_flags)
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
    let profile = "src/backend/cuda/engine/profile.cu";
    println!("cargo:rerun-if-changed={profile}");
    let mut compiler = Command::new(&nvcc_info.exe);
    if archs.iter().all(|&sm| sm < 80) {
        compiler.arg("-DNVTX_DISABLE");
    }
    let status = compiler
        .env("TMPDIR", temp)
        .args([
            "--lib",
            "-x",
            "c++",
            "-O2",
            "-Xcompiler=-fPIC",
            profile,
            "-o",
        ])
        .arg(out.join("libff_profile.a"))
        .status()
        .expect("cannot execute NVTX host compiler");
    assert!(status.success(), "NVTX range wrapper compilation failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=ff_profile");
}
