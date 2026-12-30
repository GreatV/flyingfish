mod cli;

use anyhow::{Context, Result, ensure};
use clap::{Args, Parser, Subcommand};
#[cfg(test)]
use cli::generate::generation_report;
use cli::image::parse_image_size;
#[cfg(test)]
use cli::image::png_output;
#[cfg(test)]
use cli::video::{VideoModel, check_rocm_video, detect_video_model, mp4_output};
use flyingfish::backend;
use flyingfish::format::tokenizer;
use flyingfish::generate::bench as measure;
#[cfg(test)]
use flyingfish::generate::model::check_generation_capacity;
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Parser)]
#[command(version)]
struct Cli {
    #[arg(long, env = "FLYINGFISH_MODEL")]
    model: PathBuf,
    #[arg(long, global = true, env = "FLYINGFISH_DRAFT_MODEL")]
    draft_model: Option<PathBuf>,
    #[arg(long, default_value_t = 0, global = true)]
    device: usize,
    #[arg(
        long,
        global = true,
        help = "Print placement, Lt and decode-plan diagnostics"
    )]
    verbose: bool,
    #[arg(long, default_value_t = 4096, global = true)]
    capacity: usize,
    #[arg(
        long,
        global = true,
        default_value_t = 958.0,
        help = "DRAM reference denominator in GB/s; default is an RTX 4090 reference value"
    )]
    dram_gb_s: f64,
    #[arg(
        long,
        global = true,
        default_value_t = 166.06,
        help = "GEMM reference denominator in TFLOP/s; default is an RTX 4090 reference value"
    )]
    gemm_tflops: f64,
    #[arg(
        long,
        global = true,
        help = "Prefill chunk override; default uses VRAM budget and tile shapes"
    )]
    chunk: Option<usize>,
    #[command(flatten)]
    kernels: backend::Settings,
    #[command(subcommand)]
    command: Command,
}

#[derive(Args)]
#[group(required = true, multiple = false)]
struct Input {
    #[arg(long)]
    prompt: Option<String>,
    #[arg(long, value_delimiter = ',')]
    tokens: Option<Vec<u32>>,
    #[arg(long)]
    tokens_file: Option<PathBuf>,
}

impl Input {
    fn read(&self, model: &Path) -> Result<Vec<u32>> {
        if let Some(text) = &self.prompt {
            return tokenizer::encode(model, text);
        }
        if let Some(ids) = &self.tokens {
            return Ok(ids.clone());
        }
        let file = self.tokens_file.as_ref().context("input missing")?;
        let value: serde_json::Value = serde_json::from_slice(&fs::read(file)?)?;
        let ids = if value.is_array() {
            &value
        } else {
            value
                .get("input_ids")
                .context("tokens file requires input_ids")?
        };
        let ids = if ids.get(0).is_some_and(serde_json::Value::is_array) {
            &ids[0]
        } else {
            ids
        };
        serde_json::from_value(ids.clone()).context("input_ids must be an array of token ids")
    }
}

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
enum TranscriptionFormat {
    Txt,
    Json,
    Srt,
    Vtt,
}

impl TranscriptionFormat {
    #[cfg(feature = "cuda")]
    fn extension(self) -> &'static str {
        match self {
            Self::Txt => "txt",
            Self::Json => "json",
            Self::Srt => "srt",
            Self::Vtt => "vtt",
        }
    }
}

#[derive(Args)]
struct TranscribeArgs {
    input: PathBuf,
    #[arg(long, value_enum, default_value_t = TranscriptionFormat::Txt)]
    format: TranscriptionFormat,
    #[arg(long)]
    stream: bool,
    #[arg(long, default_value = "en")]
    source_lang: String,
    #[arg(long, default_value = "en")]
    target_lang: String,
    #[arg(long, conflicts_with = "no_pnc")]
    pnc: bool,
    #[arg(long, conflicts_with = "pnc")]
    no_pnc: bool,
    #[arg(
        long,
        help = "Diarization model directory selecting the multitalker path"
    )]
    diar_model: Option<PathBuf>,
    #[arg(
        long,
        requires = "diar_model",
        help = "Masked-ASR lane masking instead of the speaker-kernel default"
    )]
    masked: bool,
    #[arg(short = 'o', long = "output")]
    output: Option<PathBuf>,
}

#[derive(Args)]
struct DiarizeArgs {
    input: PathBuf,
    #[arg(long)]
    stream: bool,
    #[arg(long, default_value_t = flyingfish::models::diarization::DIARIZATION_THRESHOLD)]
    threshold: f64,
    #[arg(short = 'o', long = "output")]
    output: Option<PathBuf>,
}

#[derive(Args)]
#[group(required = true, multiple = false)]
struct EmbedInput {
    #[arg(long)]
    text: Option<String>,
    #[arg(long)]
    input: Option<PathBuf>,
}

#[derive(Args)]
struct EmbedArgs {
    #[command(flatten)]
    input: EmbedInput,
    #[arg(short = 'o', long = "output")]
    output: Option<PathBuf>,
}

#[derive(Subcommand)]
enum Command {
    Calibrate,
    Generate {
        #[command(flatten)]
        input: Input,
        #[arg(long, default_value_t = 32)]
        max_new_tokens: usize,
        #[arg(long)]
        graph: bool,
        #[arg(long, value_parser = clap::value_parser!(u8).range(0..=4), help = "MTP depth; defaults to 0 (plain) for DeepSeek-V4.1 and 4 for other bound MTP architectures; DeepSeek-V4.1 accepts explicit depths 1 to 3; 0 selects plain generation")]
        mtp: Option<u8>,
        #[arg(long)]
        dump: Option<PathBuf>,
        #[arg(
            long,
            requires = "dump",
            help = "Zero-based decoder layer for operator trace"
        )]
        trace_layer: Option<usize>,
        #[arg(
            long,
            help = "Processor-packed image input saved by the serve input trace"
        )]
        image_tensors: Option<PathBuf>,
    },
    Transcribe(TranscribeArgs),
    Diarize(DiarizeArgs),
    Embed(EmbedArgs),
    /// Image to 3D mesh.
    #[command(name = "to-3d")]
    To3d {
        #[arg(
            value_name = "IMAGE",
            help = "input PNG with alpha; the background must already be removed (RMBG-2.0 integration is pending)"
        )]
        image: PathBuf,
        #[arg(
            long,
            help = "DINOv3 (TRELLIS.2, Pixal3D) or DINOv2 (Hi3D) encoder directory"
        )]
        dino: Option<PathBuf>,
        #[arg(
            long,
            value_name = "IMAGE",
            help = "extra Pixal3D multiview RGBA input"
        )]
        view: Vec<PathBuf>,
        #[arg(
            long,
            value_name = "JSON",
            help = "camera JSON per view with camera_angle_x, distance and mesh_scale (MoGe-2 estimation is not integrated)"
        )]
        camera: Vec<PathBuf>,
        #[arg(long, help = "NAF feature extractor directory (Pixal3D)")]
        naf: Option<PathBuf>,
        #[arg(long, help = "CLIP encoder directory (Hi3D)")]
        clip: Option<PathBuf>,
        #[arg(long, help = "coarse input mesh .ply/.obj to refine (Hi3D)")]
        mesh: Option<PathBuf>,
        #[arg(
            long,
            default_value_t = 0,
            help = "requested resolution; 0 selects the model default (Pixal3D 1536, Hi3D 512)"
        )]
        resolution: u32,
        #[arg(long, default_value_t = 1, help = "Hi3D orientation byte")]
        orientation: u8,
        #[arg(
            long,
            default_value_t = 0,
            help = "request seed for the stage noise draws"
        )]
        seed: u64,
        #[arg(
            short = 'o',
            long = "output",
            help = "output mesh (.ply or .obj); GLB, texture bake and render are out of scope"
        )]
        output: PathBuf,
    },
    Image {
        #[arg(
            long,
            required_unless_present = "requests",
            help = "Image description in natural language"
        )]
        prompt: Option<String>,
        #[arg(long, value_parser = parse_image_size, help = "Requested output size WIDTHxHEIGHT")]
        size: (usize, usize),
        #[arg(
            long,
            required_unless_present = "requests",
            help = "Image noise seed (required; no documented default)"
        )]
        seed: Option<u64>,
        #[arg(
            long,
            conflicts_with = "requests",
            help = "Prompt-expander model directory; replaces the input prompt"
        )]
        expand: Option<PathBuf>,
        #[arg(long, action = clap::ArgAction::Append, conflicts_with = "requests", help = "Upright RGB8 edit reference; repeat for multiple images")]
        edit: Vec<PathBuf>,
        #[arg(
            short = 'o',
            long = "output",
            required_unless_present = "requests",
            help = "Output .png at the requested size"
        )]
        output: Option<PathBuf>,
        #[arg(
            long,
            conflicts_with_all = ["prompt", "seed", "output"],
            help = "Image requests as JSONL with prompt, seed, output, and optional edit paths"
        )]
        requests: Option<PathBuf>,
        #[arg(long, help = "Print output size, seed and reference count as JSON")]
        json: bool,
        #[arg(
            long,
            help = "Low-precision H3 attention; the default is the publisher BF16 kernel"
        )]
        low_precision_attention: bool,
    },
    Video {
        #[arg(
            long,
            required_unless_present = "requests",
            help = "Video description in natural language"
        )]
        prompt: Option<String>,
        #[arg(long, help = "Keyframe image (required for MiniMax-H3)")]
        image: Option<PathBuf>,
        #[arg(long, help = "Final keyframe for HyperFlow; alone or with --image")]
        last_image: Option<PathBuf>,
        #[arg(
            long,
            help = "MiniMax-H3 companion checkpoint for HyperFlow text encoder and VAEs"
        )]
        base_model: Option<PathBuf>,
        #[arg(
            long,
            help = "Requested frame count; rounds up to 17n+5 (136 -> 141), published duration 5-15 s at 24 fps"
        )]
        frames: Option<usize>,
        #[arg(long, help = "Clip duration in seconds for MAGI-2 (default: 10.0)")]
        seconds: Option<f64>,
        #[arg(
            long,
            value_parser = parse_image_size,
            help = "Output WIDTHxHEIGHT for MAGI-2 (default: 1280x720)"
        )]
        size: Option<(usize, usize)>,
        #[arg(long, help = "Frame rate for MAGI-2: 25 or 12.5 (default: 25)")]
        fps: Option<f64>,
        #[arg(
            long,
            help = "Reference images or silent videos for MAGI-2: JSON list of {\"image_path\": ...} / {\"video_path\": ...} or a file holding it (reference audio is not yet integrated)"
        )]
        reference_groups: Option<String>,
        #[arg(
            long,
            help = "Noise seed (required for MiniMax-H3/HyperFlow; default: 42 for MAGI-2)"
        )]
        seed: Option<u64>,
        #[arg(
            long,
            help = "Turbo LoRA safetensors, required for MiniMax-H3 and invalid for HyperFlow (e.g. minimax_h3_fl2v_turbo_8step_v1.1_768p_bf16.safetensors)"
        )]
        lora: Option<PathBuf>,
        #[arg(
            long,
            help = "Use a GGUF Q4_0 transformer instead of transformer safetensors"
        )]
        gguf: Option<PathBuf>,
        #[arg(
            short = 'o',
            long = "output",
            required_unless_present = "requests",
            help = "Output .mp4 (requires ffmpeg on PATH) or .y4m with a sibling .wav"
        )]
        output: Option<PathBuf>,
        #[arg(
            long,
            conflicts_with_all = ["prompt", "seed", "output", "image", "last_image"],
            help = "Video requests as JSONL with prompt, seed, output, and optional image and last_image paths"
        )]
        requests: Option<PathBuf>,
        #[arg(
            long,
            help = "Print resolved output metadata, including the aligned frame count, as JSON"
        )]
        json: bool,
        #[arg(
            long,
            help = "Low-precision H3 attention; the default is the publisher BF16 kernel"
        )]
        low_precision_attention: bool,
    },
    Speak {
        #[arg(value_name = "TEXT", help = "Text to synthesize, or - to read stdin")]
        text: String,
        #[arg(long, default_value_t = 42, help = "Sampling seed")]
        seed: u64,
        #[arg(
            short = 'o',
            long = "output",
            help = "Output mono 24 kHz WAV; stdout if omitted"
        )]
        output: Option<PathBuf>,
    },
    Music {
        #[arg(long, help = "Music description in natural language")]
        prompt: String,
        #[arg(long, help = "Lyrics with optional section tags, or - to read stdin")]
        lyrics: String,
        #[arg(long, help = "Sampling seed")]
        seed: u64,
        #[arg(long, default_value_t = 1500, help = "Maximum audio frames at 25 fps")]
        frames: usize,
        #[arg(
            short = 'o',
            long = "output",
            help = "Output stereo 44.1 kHz WAV; stdout if omitted"
        )]
        output: Option<PathBuf>,
    },
    Serve {
        #[arg(long, default_value_t = 8080)]
        port: u16,
        #[arg(long, value_parser = clap::value_parser!(u8).range(0..=4), help = "MTP depth; defaults to 0 (plain) for DeepSeek-V4.1 and 4 for other bound MTP architectures; DeepSeek-V4.1 accepts explicit depths 1 to 3; 0 selects plain serving")]
        mtp: Option<u8>,
    },
    Bench {
        #[command(flatten)]
        input: Input,
        #[arg(long, default_value_t = 256)]
        steps: usize,
        #[arg(long, default_value_t = 32)]
        warmup: usize,
        #[arg(long, default_value_t = 3)]
        runs: usize,
        #[arg(long)]
        graph: bool,
    },
    ReplayDraft {
        #[arg(long)]
        plan: PathBuf,
        #[arg(long)]
        thresholds: PathBuf,
    },
    ProfileSpec {
        #[command(flatten)]
        input: Input,
    },
    VerifySpec {
        #[command(flatten)]
        input: Input,
        #[arg(long, default_value_t = 64)]
        steps: usize,
        #[arg(long, requires = "prompt_name", required_unless_present = "strict")]
        logit_limits: Option<PathBuf>,
        #[arg(long, requires = "logit_limits")]
        prompt_name: Option<String>,
        #[arg(long, conflicts_with = "logit_limits")]
        strict: bool,
        #[arg(long)]
        reference: Option<PathBuf>,
    },
    BenchSpec {
        #[command(flatten)]
        input: Input,
        #[arg(long, default_value_t = 256)]
        steps: usize,
        #[arg(long, default_value_t = 3)]
        runs: usize,
    },
    CompareSpecGraph {
        #[command(flatten)]
        input: Input,
        #[arg(long, default_value_t = 64)]
        steps: usize,
    },
    CompareTreePadding {
        #[command(flatten)]
        input: Input,
        #[arg(long, default_value_t = 9)]
        nodes: usize,
    },
    CompareTreeBuilders {
        #[command(flatten)]
        input: Input,
        #[arg(long, default_value_t = 256)]
        steps: usize,
    },
    ReplayTree {
        #[arg(long)]
        plan: PathBuf,
        #[arg(long)]
        dump: PathBuf,
        #[arg(long, value_parser=["fixture"])]
        commit_policy: String,
        #[arg(long)]
        reset_each_round: bool,
    },
    CheckTreeGreedy {
        #[command(flatten)]
        input: Input,
        #[arg(long, default_value_t = 256)]
        steps: usize,
        #[arg(long)]
        report: PathBuf,
        #[arg(long)]
        strict: bool,
        #[arg(long)]
        ignore_eos: bool,
    },
    Profile {
        #[command(flatten)]
        input: Input,
        #[arg(long, value_enum, default_value = "decode")]
        phase: measure::Phase,
        #[arg(long, default_value_t = 32)]
        warmup: usize,
        #[arg(long)]
        graph: bool,
    },
    Inspect,
    Verify {
        #[arg(long)]
        fixture: PathBuf,
        #[arg(long)]
        hidden_limits: PathBuf,
        #[arg(long)]
        logit_limits: PathBuf,
        #[arg(long)]
        graph: bool,
    },
    ComparePrefill {
        #[arg(long)]
        fixture: PathBuf,
        #[arg(long)]
        dump: PathBuf,
        #[arg(long)]
        hidden_limits: PathBuf,
        #[arg(long)]
        logit_limits: PathBuf,
    },
    CompareLog {
        #[arg(long)]
        fixture: PathBuf,
        #[arg(long)]
        log: PathBuf,
        #[arg(long)]
        hidden_limits: PathBuf,
        #[arg(long)]
        logit_limits: PathBuf,
    },
    Tokenize {
        #[arg(long)]
        prompt: String,
    },
}

fn normalize_budget(cli: &mut Cli) {
    if cli.draft_model.is_none() {
        cli.kernels.spec_budget = backend::SpecBudget::Chain;
    }
}

fn resolve_mtp(requested: Option<u8>, component: bool, plain_selected: bool) -> Result<Option<u8>> {
    match requested {
        Some(0) => Ok(None),
        Some(depth) => {
            ensure!(depth <= 4, "MTP depth must be 0..=4");
            ensure!(
                !plain_selected,
                "MTP cannot combine --draft-model, --dump, --trace-layer or --image-tensors"
            );
            ensure!(
                component,
                "checkpoint has no MTP component with a bound decode path"
            );
            Ok(Some(depth))
        }
        None => Ok((component && !plain_selected).then_some(4)),
    }
}

fn checkpoint_mtp(dir: &Path, requested: Option<u8>, plain_selected: bool) -> Result<Option<u8>> {
    let component = if requested == Some(0) || (requested.is_none() && plain_selected) {
        false
    } else {
        flyingfish::format::checkpoint::has_mtp_component(dir)?
    };
    let requested = if requested.is_none() && component && !plain_selected {
        let architecture = flyingfish::model_spec::ModelSpec::read(dir)?.architecture;
        Some(
            if architecture == flyingfish::model_spec::Architecture::DeepseekV41 {
                0
            } else {
                4
            },
        )
    } else {
        requested
    };
    resolve_mtp(requested, component, plain_selected)
}

impl Cli {
    #[cfg(any(feature = "cuda", feature = "rocm", feature = "tpu"))]
    fn runtime_dir(&self) -> PathBuf {
        self.kernels
            .runtime_dir
            .clone()
            .expect("runtime directory resolved at startup")
    }
}

fn run() -> Result<()> {
    let mut cli = Cli::parse();
    normalize_budget(&mut cli);
    let runtime_dir =
        flyingfish::RunOptions::resolve_runtime_dir(cli.kernels.runtime_dir.as_deref())?;
    if cli.verbose {
        eprintln!("runtime_dir={}", runtime_dir.display());
    }
    cli.kernels.runtime_dir = Some(runtime_dir);
    cli.model = cli
        .model
        .canonicalize()
        .context("resolve model directory")?;
    eprintln!("model={}", cli.model.display());
    match &cli.command {
        Command::Calibrate => cli::bench::calibrate(&cli),
        Command::Generate { .. } => cli::generate::run(&cli),
        Command::Transcribe(args) => cli::transcribe::transcribe(&cli, args),
        Command::Diarize(args) => cli::diarize::diarize(&cli, args),
        Command::Embed(args) => cli::embed::embed(&cli, args),
        Command::Image { .. } => cli::image::run(&cli),
        Command::To3d { .. } => cli::to3d::run(&cli),
        Command::Video { .. } => cli::video::video(&cli),
        Command::Speak { text, seed, output } => {
            cli::speak::speak(&cli, text, *seed, output.as_deref())
        }
        Command::Music {
            prompt,
            lyrics,
            seed,
            frames,
            output,
        } => cli::music::music(&cli, prompt, lyrics, *seed, *frames, output.as_deref()),
        Command::Serve { .. } => cli::serve::run(&cli),
        Command::Bench {
            input,
            steps,
            warmup,
            runs,
            graph,
        } => cli::bench::bench(&cli, input, *steps, *warmup, *runs, *graph),
        Command::Profile { .. } => cli::bench::profile(&cli),
        Command::ProfileSpec { .. }
        | Command::ReplayDraft { .. }
        | Command::VerifySpec { .. }
        | Command::ReplayTree { .. }
        | Command::CheckTreeGreedy { .. }
        | Command::CompareTreePadding { .. }
        | Command::CompareSpecGraph { .. }
        | Command::CompareTreeBuilders { .. }
        | Command::BenchSpec { .. } => cli::speculative::run(&cli),
        Command::Inspect
        | Command::Verify { .. }
        | Command::ComparePrefill { .. }
        | Command::CompareLog { .. }
        | Command::Tokenize { .. } => cli::verify::run(&cli),
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error:#}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests;
