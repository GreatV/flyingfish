use super::bf16;
use anyhow::{Context, Result, bail, ensure};
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::path::{Path, PathBuf};

const CODE_EXPR: &str = "(frame * 17 + book * 13 + 3) % 2047";
const SHORT_MAX: f64 = 0.5;
const SHORT_RMSE: f64 = 0.011573881842195988;
const LONG_MAX: f64 = 10.3125;
const LONG_RMSE: f64 = 0.05359283462166786;
const FORCED_BB_MAX: f64 = 0.8125;
const FORCED_BB_RMSE: f64 = 0.025961503386497498;
const FORCED_DP_MAX: f64 = 0.875;
const FORCED_DP_RMSE: f64 = 0.058841850608587265;
const SLIDE_MAX: f64 = 16.0;
const SLIDE_RMSE: f64 = 0.11044254899024963;
const SLIDE_RMSE_TEXT: &str = "0.11044254899024963";
const SIGNAL_MAX: f64 = 3.0;
const SIGNAL_RMSE: f64 = 0.08392622321844101;
const SIGNAL_RMSE_TEXT: &str = "0.08392622321844101";
const M1_BB_MAX: f64 = 0.25;
const M1_BB_RMSE: f64 = 0.039339788258075714;
const M1_BB_RMSE_TEXT: &str = "0.039339788258075714";
const M1_DP_MAX: f64 = 0.375;
const M1_DP_RMSE: f64 = 0.050264500081539154;
const M1_DP_RMSE_TEXT: &str = "0.050264500081539154";
const M1_TEXT: usize = 7;
const M1_STEPS: usize = 4;
const M1_AUDIO: usize = 3;
const M1_IDS: [i32; M1_STEPS] = [404, 1014, 1248, 1119];
const RESERVED_START: usize = 2048;
const RESERVED_END: usize = 2051;

struct Sequence {
    ids: Vec<i32>,
    text: Vec<usize>,
    audio: Vec<usize>,
    eos: Vec<usize>,
    codes: Vec<i32>,
}

struct GateBar {
    tensor: &'static str,
    plant: &'static str,
    source: &'static str,
    tau_max: f64,
    tau_rmse: f64,
    nominal: bool,
    rmse_detect: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GateStatus {
    Pass,
    Defect,
    ProtocolFail,
}

impl GateStatus {
    fn label(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Defect => "DEFECT",
            Self::ProtocolFail => "PROTOCOL_FAIL",
        }
    }
}

const SHORT_NOMINAL: GateBar = GateBar {
    tensor: "projected_text",
    plant: "nominal",
    source: "short_floors.projected_text",
    tau_max: SHORT_MAX,
    tau_rmse: SHORT_RMSE,
    nominal: true,
    rmse_detect: false,
};
const SHORT_ROPE: GateBar = GateBar {
    tensor: "projected_text",
    plant: "text_encoder_rope_omitted",
    source: "short_floors.projected_text",
    tau_max: SHORT_MAX,
    tau_rmse: SHORT_RMSE,
    nominal: false,
    rmse_detect: false,
};
const LONG_NOMINAL: GateBar = GateBar {
    tensor: "projected_text",
    plant: "nominal",
    source: "long_floors.projected_text",
    tau_max: LONG_MAX,
    tau_rmse: LONG_RMSE,
    nominal: true,
    rmse_detect: false,
};
const SLIDE_NOMINAL: GateBar = GateBar {
    tensor: "sliding_hidden",
    plant: "nominal",
    source: "slide_floors.sliding_hidden",
    tau_max: SLIDE_MAX,
    tau_rmse: SLIDE_RMSE,
    nominal: true,
    rmse_detect: false,
};
const SIGNAL_NOMINAL: GateBar = GateBar {
    tensor: "sliding_hidden",
    plant: "nominal",
    source: "slide_signal_floors.sliding_hidden",
    tau_max: SIGNAL_MAX,
    tau_rmse: SIGNAL_RMSE,
    nominal: true,
    rmse_detect: false,
};
const SIGNAL_IGNORED: GateBar = GateBar {
    tensor: "sliding_hidden",
    plant: "text_encoder_window_ignored",
    source: "slide_signal_floors.sliding_hidden",
    tau_max: SIGNAL_MAX,
    tau_rmse: SIGNAL_RMSE,
    nominal: false,
    rmse_detect: true,
};
const FORCED_BB_NOMINAL: GateBar = GateBar {
    tensor: "backbone_logits",
    plant: "nominal",
    source: "forced_floors.backbone_logits",
    tau_max: FORCED_BB_MAX,
    tau_rmse: FORCED_BB_RMSE,
    nominal: true,
    rmse_detect: false,
};
const FORCED_BB_AUDIO: GateBar = GateBar {
    tensor: "backbone_logits",
    plant: "audio_codebook_index",
    source: "forced_floors.backbone_logits",
    tau_max: FORCED_BB_MAX,
    tau_rmse: FORCED_BB_RMSE,
    nominal: false,
    rmse_detect: false,
};
const FORCED_DP_NOMINAL: GateBar = GateBar {
    tensor: "depth_logits",
    plant: "nominal",
    source: "forced_floors.depth_logits",
    tau_max: FORCED_DP_MAX,
    tau_rmse: FORCED_DP_RMSE,
    nominal: true,
    rmse_detect: false,
};
const FORCED_DP_HEAD: GateBar = GateBar {
    tensor: "depth_logits",
    plant: "depth_head_codebook",
    source: "forced_floors.depth_logits",
    tau_max: FORCED_DP_MAX,
    tau_rmse: FORCED_DP_RMSE,
    nominal: false,
    rmse_detect: false,
};
const M1_BB_NOMINAL: GateBar = GateBar {
    tensor: "backbone_scores",
    plant: "nominal",
    source: "floors-forced.backbone_scores",
    tau_max: M1_BB_MAX,
    tau_rmse: M1_BB_RMSE,
    nominal: true,
    rmse_detect: false,
};
const M1_BB_AUDIO: GateBar = GateBar {
    tensor: "backbone_scores",
    plant: "audio_embedding_row",
    source: "floors-forced.backbone_scores",
    tau_max: M1_BB_MAX,
    tau_rmse: M1_BB_RMSE,
    nominal: false,
    rmse_detect: false,
};
const M1_DP_NOMINAL: GateBar = GateBar {
    tensor: "depth_scores",
    plant: "nominal",
    source: "floors-forced.depth_scores",
    tau_max: M1_DP_MAX,
    tau_rmse: M1_DP_RMSE,
    nominal: true,
    rmse_detect: false,
};
const M1_DP_HEAD: GateBar = GateBar {
    tensor: "depth_scores",
    plant: "depth_head_codebook",
    source: "floors-forced.depth_scores",
    tau_max: M1_DP_MAX,
    tau_rmse: M1_DP_RMSE,
    nominal: false,
    rmse_detect: false,
};

struct RuntimeDir(PathBuf);

impl RuntimeDir {
    fn create() -> Result<Self> {
        Self::with_prefix("n8-m0")
    }

    fn with_prefix(prefix: &str) -> Result<Self> {
        let path = std::env::temp_dir().join(format!("{prefix}-{}", std::process::id()));
        if path.exists() {
            std::fs::remove_dir_all(&path)?;
        }
        std::fs::create_dir(&path)?;
        Ok(Self(path))
    }
}

impl Drop for RuntimeDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn env_path(name: &str, dir: bool) -> Result<PathBuf> {
    let value = std::env::var(name).with_context(|| format!("missing {name}"))?;
    let path = PathBuf::from(value);
    ensure!(
        if dir { path.is_dir() } else { path.is_file() },
        "{name} is not a {}",
        if dir { "directory" } else { "file" }
    );
    Ok(path)
}

fn lock_tau_literals() -> Result<()> {
    ensure!(
        SHORT_MAX.to_bits() == 0x3fe0000000000000,
        "short max_abs bits"
    );
    ensure!(
        SHORT_RMSE.to_bits() == 0x3f87b40c20000000,
        "short rmse bits"
    );
    ensure!(
        LONG_MAX.to_bits() == 0x4024a00000000000,
        "long max_abs bits"
    );
    ensure!(LONG_RMSE.to_bits() == 0x3fab708520000000, "long rmse bits");
    ensure!(
        FORCED_BB_MAX.to_bits() == 0x3fea000000000000,
        "forced backbone max_abs bits"
    );
    ensure!(
        FORCED_BB_RMSE.to_bits() == 0x3f9a95a700000000,
        "forced backbone rmse bits"
    );
    ensure!(
        FORCED_DP_MAX.to_bits() == 0x3fec000000000000,
        "forced depth max_abs bits"
    );
    ensure!(
        FORCED_DP_RMSE.to_bits() == 0x3fae2084e0000000,
        "forced depth rmse bits"
    );
    ensure!(
        SLIDE_MAX.to_bits() == 0x4030000000000000,
        "slide max_abs bits"
    );
    ensure!(
        SLIDE_RMSE.to_bits() == 0x3fbc45f680000000,
        "slide rmse bits"
    );
    ensure!(
        SIGNAL_MAX.to_bits() == 0x4008000000000000,
        "signal max_abs bits"
    );
    ensure!(
        SIGNAL_RMSE.to_bits() == 0x3fb57c3060000000,
        "signal rmse bits"
    );
    Ok(())
}

fn check_header(doc: &Value, schema: &str) -> Result<()> {
    ensure!(doc["schema"].as_str() == Some(schema), "schema {schema}");
    ensure!(
        doc["candidate_run"].as_bool() == Some(false),
        "candidate_run"
    );
    ensure!(
        doc["fixture"]["code"].as_str() == Some(CODE_EXPR),
        "fixture code"
    );
    Ok(())
}

fn check_shapes(doc: &Value, shapes: &[(&str, &[u64])]) -> Result<()> {
    for &(name, shape) in shapes {
        let got = doc["tensors"][name]["shape"]
            .as_array()
            .with_context(|| format!("{name} shape"))?;
        ensure!(got.len() == shape.len(), "{name} rank");
        for (item, want) in got.iter().zip(shape.iter()) {
            ensure!(item.as_u64() == Some(*want), "{name} shape");
        }
    }
    Ok(())
}

fn check_tau(
    text: &str,
    doc: &Value,
    tensor: &str,
    max_abs: f64,
    rmse: f64,
    rmse_text: &str,
) -> Result<()> {
    ensure!(text.contains(rmse_text), "{tensor} rmse decimal missing");
    let tau = &doc["tensors"][tensor]["tau"];
    let got_max = tau["max_abs"].as_f64().context("tau max_abs")?;
    let got_rmse = tau["rmse"].as_f64().context("tau rmse")?;
    ensure!(
        got_max.to_bits() == max_abs.to_bits(),
        "{tensor} tau max_abs"
    );
    ensure!(got_rmse.to_bits() == rmse.to_bits(), "{tensor} tau rmse");
    let binds = &doc["tensors"][tensor]["eps_min_binds"];
    ensure!(
        binds["max_abs"].as_bool() == Some(false),
        "{tensor} eps_min_binds"
    );
    ensure!(
        binds["rmse"].as_bool() == Some(false),
        "{tensor} eps_min_binds"
    );
    Ok(())
}

fn check_controls(doc: &Value, pairs: &[(&str, &str)]) -> Result<()> {
    let controls = doc["controls"].as_array().context("controls")?;
    for &(tensor, name) in pairs {
        let found = controls.iter().any(|item| {
            item["tensor"].as_str() == Some(tensor)
                && item["name"].as_str() == Some(name)
                && item["measured"].as_bool() == Some(false)
        });
        ensure!(found, "control {tensor} {name}");
    }
    Ok(())
}

fn floor_doc(name: &str) -> Result<(String, Value)> {
    let text = std::fs::read_to_string(env_path(name, false)?)?;
    let doc = serde_json::from_str(&text)?;
    Ok((text, doc))
}

fn assert_frozen_floors() -> Result<()> {
    lock_tau_literals()?;
    let (short, short_doc) = floor_doc("N8_FLOORS")?;
    let (long, long_doc) = floor_doc("N8_FLOORS_LONG")?;
    let (forced, forced_doc) = floor_doc("N8_FLOORS_LONG_FORCED")?;
    check_header(&short_doc, "n8-m0-v1")?;
    check_header(&long_doc, "n8-m0-long-v1")?;
    check_header(&forced_doc, "n8-m0-long-forced-v1")?;
    check_shapes(
        &short_doc,
        &[
            ("projected_text", &[1, 6, 2048]),
            ("backbone_logits", &[1, 8, 2052]),
            ("depth_logits", &[2, 15, 2051]),
        ],
    )?;
    check_shapes(
        &long_doc,
        &[
            ("projected_text", &[1, 652, 2048]),
            ("backbone_logits", &[1, 716, 2052]),
            ("depth_logits", &[64, 15, 2051]),
        ],
    )?;
    check_shapes(
        &forced_doc,
        &[
            ("backbone_logits", &[1, 716, 2052]),
            ("depth_logits", &[64, 15, 2051]),
        ],
    )?;
    check_tau(
        &short,
        &short_doc,
        "projected_text",
        SHORT_MAX,
        SHORT_RMSE,
        "0.011573881842195988",
    )?;
    check_tau(
        &long,
        &long_doc,
        "projected_text",
        LONG_MAX,
        LONG_RMSE,
        "0.05359283462166786",
    )?;
    check_tau(
        &forced,
        &forced_doc,
        "backbone_logits",
        FORCED_BB_MAX,
        FORCED_BB_RMSE,
        "0.025961503386497498",
    )?;
    check_tau(
        &forced,
        &forced_doc,
        "depth_logits",
        FORCED_DP_MAX,
        FORCED_DP_RMSE,
        "0.058841850608587265",
    )?;
    check_controls(
        &short_doc,
        &[
            ("projected_text", "text_encoder_rope_position"),
            ("backbone_logits", "audio_embedding_row"),
            ("depth_logits", "depth_head_codebook"),
        ],
    )?;
    check_controls(
        &long_doc,
        &[
            ("projected_text", "text_encoder_sliding_window"),
            ("backbone_logits", "audio_embedding_row"),
            ("depth_logits", "depth_head_codebook"),
        ],
    )?;
    check_controls(
        &forced_doc,
        &[
            ("backbone_logits", "audio_embedding_row"),
            ("depth_logits", "depth_head_codebook"),
        ],
    )?;
    Ok(())
}

fn assert_slide_floors() -> Result<()> {
    ensure!(
        SLIDE_MAX.to_bits() != 0 && SLIDE_RMSE.to_bits() != 0,
        "slide tau unset"
    );
    let (text, doc) = floor_doc("N8_FLOORS_SLIDE")?;
    check_header(&doc, "n8-m0-long-slide-v1")?;
    check_shapes(&doc, &[("sliding_hidden", &[1, 652, 1152])])?;
    check_tau(
        &text,
        &doc,
        "sliding_hidden",
        SLIDE_MAX,
        SLIDE_RMSE,
        SLIDE_RMSE_TEXT,
    )?;
    check_controls(&doc, &[("sliding_hidden", "text_encoder_sliding_window")])?;
    Ok(())
}

fn assert_signal_floors() -> Result<()> {
    let (text, doc) = floor_doc("N8_FLOORS_SLIDE_SIGNAL")?;
    ensure!(
        doc["schema"].as_str() == Some("n8-m0-long-slide-signal-v1"),
        "signal schema"
    );
    ensure!(
        doc["candidate_run"].as_bool() == Some(false),
        "signal candidate_run"
    );
    ensure!(doc["fixture"]["far_rows"].as_u64() == Some(16), "far rows");
    ensure!(
        doc["fixture"]["sliding_window"].as_u64() == Some(512),
        "signal window"
    );
    ensure!(doc["fixture"]["layer"].as_u64() == Some(0), "signal layer");
    check_shapes(&doc, &[("sliding_hidden", &[1, 652, 1152])])?;
    check_tau(
        &text,
        &doc,
        "sliding_hidden",
        SIGNAL_MAX,
        SIGNAL_RMSE,
        SIGNAL_RMSE_TEXT,
    )?;
    let name = ["text_encoder_window_", "ignored"].concat();
    check_controls(&doc, &[("sliding_hidden", name.as_str())])?;
    Ok(())
}

#[test]
fn gemm_leaves_pad_rows() {
    let engine = include_str!("engine_breeze.rs");
    let start = engine.find("fn gemm(").expect("gemm");
    let body = &engine[start..];
    let end = body.find("\nfn ").expect("next fn");
    let body = &body[..end];
    assert!(!body.contains("memset"), "gemm pad memset");
    assert!(engine.contains("0x4280"), "pad garbage bits");
}

#[test]
fn rope_omitted_table_is_identity() -> Result<()> {
    let identity = super::identity_rope_table(2, super::TEXT_DIM)?;
    let dim = super::TEXT_DIM;
    for position in 0..2 {
        let row = &identity[position * dim..(position + 1) * dim];
        for pair in 0..dim / 2 {
            ensure!(row[pair] == bf16::ONE, "identity cos");
            ensure!(row[dim / 2 + pair] == bf16::ZERO, "identity sin");
        }
    }
    let slide = super::rope_table(2, dim, super::text_rope_law(false))?;
    position_zero(&slide, dim)?;
    ensure!(slide[..dim] == identity[..dim], "position 0 sliding table");
    ensure!(
        slide[dim..] != identity[dim..],
        "position 1 sliding table is identity"
    );
    let kernel = include_str!("../../../kernels/rope.cu");
    ensure!(
        !kernel.contains("KEY_CACHE_TABLE"),
        "rope kernel indexes keys by a cache table"
    );
    ensure!(
        kernel
            .matches("qknorm_rope_kv_impl<true, true, true, false, false, true, false, true>(")
            .count()
            == 1,
        "one_plus instantiation"
    );
    // Gate-bar plant literals are in engine_breeze_tests.rs.
    let engine = concat!(
        include_str!("engine_breeze.rs"),
        include_str!("engine_breeze_tests.rs"),
    );
    let rope_metric = ["text_encoder_rope_", "omitted"].concat();
    let window_metric = ["text_encoder_window_", "ignored"].concat();
    let detect = ["rmse_detect: ", "true"].concat();
    let old_theta = ["planted_rope_", "theta"].concat();
    let old_shift = ["text_slide_", "shift"].concat();
    let old_base = ["TextPlant::", "RopeBase"].concat();
    let old_variant = ["TextPlant::", "SlidingWindow"].concat();
    let old_metric = ["text_encoder_rope_", "base"].concat();
    ensure!(
        engine.matches(&rope_metric).count() == 1,
        "rope omitted metric"
    );
    ensure!(
        engine.matches(&window_metric).count() == 1,
        "window ignored metric"
    );
    ensure!(
        engine.matches(&detect).count() == 1,
        "one rmse detection bar"
    );
    ensure!(!engine.contains(&old_theta), "old rope base function");
    ensure!(!engine.contains(&old_shift), "one-key window flash");
    ensure!(!engine.contains(&old_base), "rope base plant");
    ensure!(!engine.contains(&old_variant), "one-key window plant");
    ensure!(!engine.contains(&old_metric), "rope base metric");
    Ok(())
}

#[test]
fn audio_plant_wraps_every_codebook() {
    let mut seen = [false; super::BOOKS];
    for book in 0..super::BOOKS {
        let source = super::audio_source_book(book);
        assert!(source < super::BOOKS && !seen[source]);
        seen[source] = true;
        assert_eq!(source, (book + 1) % super::BOOKS);
    }
    assert!(seen.iter().all(|hit| *hit));
    assert_eq!(super::audio_source_book(super::BOOKS - 1), 0);
    let kernel = include_str!("../../../kernels/embed.cu");
    assert!(kernel.contains("(size_t)book * (unsigned)vocab"));
    let engine = include_str!("engine_breeze.rs");
    assert!(engine.contains("audio_source_book(book)"));
    let old = ["audio_codes", "[0]"].concat();
    assert!(!engine.contains(&old));
}

#[test]
fn decode_shape_accepts_64_frames_and_rejects_65() -> Result<()> {
    let text_rows = 7;
    let audio_steps = 4;
    let projected = vec![0f32; text_rows * super::BB_H];
    let fed = vec![0i32; audio_steps * super::BOOKS];
    let frames_64 = vec![0i32; super::DP_FRAMES * super::BOOKS];
    let cond_64 = vec![0f32; super::DP_FRAMES * super::BB_H];
    let (steps, depth) = super::decode_shape(
        &projected,
        &cond_64,
        text_rows,
        &fed,
        &frames_64,
        super::GREEDY_GEOMETRY,
    )?;
    ensure!(
        steps == audio_steps && depth == super::DP_FRAMES,
        "64 frames"
    );
    let frames_65 = vec![0i32; (super::DP_FRAMES + 1) * super::BOOKS];
    let cond_65 = vec![0f32; (super::DP_FRAMES + 1) * super::BB_H];
    ensure!(
        super::decode_shape(
            &projected,
            &cond_65,
            text_rows,
            &fed,
            &frames_65,
            super::GREEDY_GEOMETRY
        )
        .is_err(),
        "65 frames"
    );
    Ok(())
}

#[test]
#[ignore = "requires GPU lease and Breeze weights"]
fn breeze_depth_min_generation_mlp_scratch() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let weights = env_path("N8_WEIGHTS", true)?;
    let runtime = RuntimeDir::with_prefix("n8-depth-min")?;
    let mut model = super::Breeze::load_for_generation(&weights, &runtime.0, 0, 3, 1)?;
    model.set_graph(false);
    let cond = vec![0.0f32; super::BB_H];
    let codes = vec![0i32; super::DP_ROWS];
    let scores = model.depth(&cond, &codes, 1, false)?;
    ensure!(scores.len() == super::HEAD_N * super::CODEBOOK as usize);
    ensure!(scores.iter().all(|value| value.is_finite()), "depth scores");
    println!("BREEZE_DEPTH_MIN_SCRATCH PASS frames=1");
    Ok(())
}

#[test]
#[ignore = "requires GPU lease and Breeze weights"]
fn breeze_default_text_max_mlp_scratch() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let weights = env_path("N8_WEIGHTS", true)?;
    let runtime = RuntimeDir::with_prefix("n8-text-max")?;
    let mut model = super::Breeze::load(&weights, &runtime.0)?;
    model.set_graph(false);
    let ids = vec![2u32; super::TEXT_MAX];
    let projected = model.text(&ids, super::TextPlant::Nominal)?;
    ensure!(projected.len() == super::TEXT_MAX * super::BB_H);
    ensure!(
        projected.iter().all(|value| value.is_finite()),
        "text output"
    );
    println!("BREEZE_DEFAULT_TEXT_SCRATCH PASS text_rows=652");
    Ok(())
}

#[test]
#[ignore = "requires GPU lease and Breeze weights"]
fn breeze_depth_one_text_one_frame_shared_kv() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let weights = env_path("N8_WEIGHTS", true)?;
    let runtime = RuntimeDir::with_prefix("n8-depth-shared-kv")?;
    let mut model = super::Breeze::load_for_generation(&weights, &runtime.0, 0, 1, 1)?;
    model.set_graph(false);
    let cond = vec![0.0f32; super::BB_H];
    let codes = vec![0i32; super::DP_ROWS];
    let scores = model.depth(&cond, &codes, 1, false)?;
    ensure!(scores.len() == super::HEAD_N * super::CODEBOOK as usize);
    ensure!(scores.iter().all(|value| value.is_finite()), "depth scores");
    println!(
        "BREEZE_DEPTH_SHARED_KV PASS text_rows=1 frames=1 kv_elems={}",
        super::DP_KV * super::DP_ROWS * super::DP_DIM
    );
    Ok(())
}

#[test]
#[ignore = "requires GPU lease and Breeze weights"]
fn breeze_backbone_full_sequence_max_geometry() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let weights = env_path("N8_WEIGHTS", true)?;
    let prompt = [2, 262146, 9259];
    let runtime = RuntimeDir::with_prefix("n8-full-sequence")?;
    let mut model = super::Breeze::load_for_generation(&weights, &runtime.0, 0, prompt.len(), 750)?;
    model.set_graph(false);
    let projected = model.text(&prompt, super::TextPlant::Nominal)?;
    let audio = 750;
    let positions = super::Positions {
        text: (0..prompt.len()).collect(),
        audio: (prompt.len()..prompt.len() + audio).collect(),
        eos: Vec::new(),
        seq: prompt.len() + audio,
    };
    let codes = vec![0i32; audio * super::BOOKS];
    let logits = model.backbone(&projected, &positions, &codes, false)?;
    ensure!(
        logits.len() == (prompt.len() + audio) * super::BB_VOCAB,
        "full-sequence logits extent"
    );
    ensure!(
        logits.iter().all(|value| value.is_finite()),
        "full-sequence logits"
    );
    println!("BREEZE_FULL_SEQUENCE PASS text_rows=3 audio_frames=750");
    Ok(())
}

#[test]
#[ignore = "requires GPU lease and publisher prompt fixture"]
fn breeze_repeated_generation_resets_history() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let fixture = env_path("N8_SAMPLE_PREFIX", false)?;
    let weights = env_path("N8_WEIGHTS", true)?;
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(fixture)?)?;
    let prompt = doc["prompt_ids"]
        .as_array()
        .context("prompt ids")?
        .iter()
        .map(|value| u32::try_from(value.as_u64().context("prompt id")?).context("prompt id"))
        .collect::<Result<Vec<_>>>()?;
    let runtime = RuntimeDir::with_prefix("n8-history-reset")?;
    let mut model = super::Breeze::load_for_generation(&weights, &runtime.0, 0, prompt.len(), 64)?;
    let projected = model.text(&prompt, super::TextPlant::Nominal)?;
    let sampling = crate::sampling::Sampling::new(0.9, 50, 1.0, 1.1)?;
    let first = model.sample_decode(&projected, prompt.len(), sampling, 18)?;
    let second = model.sample_decode(&projected, prompt.len(), sampling, 18)?;
    ensure!(first == second, "repeated generation history differs");
    println!(
        "BREEZE_HISTORY_RESET PASS frames={}",
        first.len() / super::BOOKS
    );
    Ok(())
}

#[test]
#[ignore = "requires GPU lease and publisher prompt fixture"]
fn breeze_generation_graph_tracks_seed_and_sampling() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let fixture = env_path("N8_SAMPLE_PREFIX", false)?;
    let weights = env_path("N8_WEIGHTS", true)?;
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(fixture)?)?;
    let prompt = doc["prompt_ids"]
        .as_array()
        .context("prompt ids")?
        .iter()
        .map(|value| u32::try_from(value.as_u64().context("prompt id")?).context("prompt id"))
        .collect::<Result<Vec<_>>>()?;
    let initial = crate::sampling::Sampling::new(0.9, 50, 1.0, 1.1)?;
    let changed = crate::sampling::Sampling::new(1.2, 7, 0.75, 1.1)?;
    let runtime = RuntimeDir::with_prefix("n8-generation-state")?;
    let mut model = super::Breeze::load_for_generation(&weights, &runtime.0, 0, prompt.len(), 64)?;
    let projected = model.text(&prompt, super::TextPlant::Nominal)?;
    let first = model.sample_decode(&projected, prompt.len(), initial, 18)?;
    let second = model.sample_decode(&projected, prompt.len(), changed, 19)?;
    let fresh_runtime = RuntimeDir::with_prefix("n8-generation-fresh")?;
    let mut fresh =
        super::Breeze::load_for_generation(&weights, &fresh_runtime.0, 0, prompt.len(), 64)?;
    let fresh_projected = fresh.text(&prompt, super::TextPlant::Nominal)?;
    let expected = fresh.sample_decode(&fresh_projected, prompt.len(), changed, 19)?;
    ensure!(first != second, "changed generation did not differ");
    ensure!(second == expected, "second generation reused graph inputs");
    println!(
        "BREEZE_GENERATION_STATE PASS frames={}",
        second.len() / super::BOOKS
    );
    Ok(())
}

#[test]
#[ignore = "requires GPU lease"]
fn breeze_head_in_covers_padded_gemm_rows() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let device = super::Device::new(0)?;
    for max_new_tokens in 1..=16 {
        let geometry = super::generation_geometry(13, max_new_tokens)?;
        let buf = super::alloc_buf(&device.stream, geometry)?;
        ensure!(
            buf.head_in.len()
                == geometry.frames.max(super::gemm_rows(1, super::DP_H)) * super::DP_H,
            "head_in rows for max_new_tokens={max_new_tokens}"
        );
    }
    println!("BREEZE_HEAD_IN PASS max_new_tokens=1..16");
    Ok(())
}

#[test]
#[ignore = "requires GPU lease and publisher prompt fixture"]
fn breeze_sample_decode_eager_graph_match() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let fixture = env_path("N8_SAMPLE_PREFIX", false)?;
    let weights = env_path("N8_WEIGHTS", true)?;
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(fixture)?)?;
    let prompt = doc["prompt_ids"]
        .as_array()
        .context("prompt ids")?
        .iter()
        .map(|value| u32::try_from(value.as_u64().context("prompt id")?).context("prompt id"))
        .collect::<Result<Vec<_>>>()?;
    let run = |graph| -> Result<Vec<i32>> {
        let runtime = RuntimeDir::with_prefix("n8-depth-counter")?;
        let mut model =
            super::Breeze::load_for_generation(&weights, &runtime.0, 0, prompt.len(), 750)?;
        model.set_graph(graph);
        let projected = model.text(&prompt, super::TextPlant::Nominal)?;
        model.sample_decode(
            &projected,
            prompt.len(),
            crate::sampling::Sampling::new(0.9, 50, 1.0, 1.1)?,
            18,
        )
    };
    let eager = run(false)?;
    let graph = run(true)?;
    let mismatch = eager
        .iter()
        .zip(&graph)
        .position(|(a, b)| a != b)
        .map(|index| index / super::BOOKS);
    println!(
        "BREEZE_DEPTH_COUNTER_CONTROL eager_frames={} graph_frames={} first_mismatch={:?}",
        eager.len() / super::BOOKS,
        graph.len() / super::BOOKS,
        mismatch
    );
    ensure!(eager.len() == 50 * super::BOOKS, "eager trajectory length");
    ensure!(eager == graph, "eager/graph sampled trajectories differ");
    Ok(())
}

#[test]
#[ignore = "requires GPU lease and publisher Philox fixture"]
fn breeze_sample_prefix_matches_publisher_philox() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let fixture = env_path("N8_SAMPLE_PREFIX", false)?;
    let weights = env_path("N8_WEIGHTS", true)?;
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(fixture)?)?;
    let prompt = doc["prompt_ids"]
        .as_array()
        .context("prompt ids")?
        .iter()
        .map(|value| u32::try_from(value.as_u64().context("prompt id")?).context("prompt id"))
        .collect::<Result<Vec<_>>>()?;
    let expected = doc["expected_codes"]
        .as_array()
        .context("expected codes")?
        .iter()
        .map(|value| {
            i32::try_from(value.as_i64().context("expected code")?).context("expected code")
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(expected.len() == super::BOOKS, "expected frame");
    let runtime = RuntimeDir::with_prefix("n8-sample-prefix")?;
    let mut model = super::Breeze::load_for_generation(&weights, &runtime.0, 0, prompt.len(), 1)?;
    let projected = model.text(&prompt, super::TextPlant::Nominal)?;
    let codes = model.sample_decode(
        &projected,
        prompt.len(),
        crate::sampling::Sampling::new(0.9, 50, 1.0, 1.1)?,
        42,
    )?;
    ensure!(
        codes[..6] == expected[..6],
        "sampled prefix {codes:?} != {expected:?}"
    );
    ensure!(
        codes.iter().all(|id| (0..2048).contains(id)),
        "reserved sampled token {codes:?}"
    );
    println!("BREEZE_SAMPLE_PREFIX PASS frames=1 prefix_books=6 seed=42");
    Ok(())
}

#[test]
#[ignore = "requires GPU lease and publisher teacher trace"]
fn breeze_teacher_eos_matches_publisher_frames() -> Result<()> {
    const TRANSFORM_MAX: f32 = 1e-5;
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let trace = env_path("N8_TRACE", false)?;
    let weights = env_path("N8_WEIGHTS", true)?;
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(trace)?)?;
    let (row_limit, eos_limit, probability_limit) = match (
        doc["text"].as_str().context("trace text")?,
        doc["seed"].as_u64().context("trace seed")?,
    ) {
        ("Hello", 7) => (0.25, 0.125, 0.00012043921742588282),
        ("Hello", 42) => (0.25, 0.125, 0.00008791335858404636),
        ("(sigh) Welcome aboard. Your journey begins now.", 12345) => {
            (0.5, 0.5, 0.0026555173099040986)
        }
        (text, seed) => bail!("no frozen EOS bars for {text} seed {seed}"),
    };
    let prompt = doc["prompt_ids"]
        .as_array()
        .context("prompt ids")?
        .iter()
        .map(|value| u32::try_from(value.as_u64().context("prompt id")?).context("prompt id"))
        .collect::<Result<Vec<_>>>()?;
    let codes = doc["codes"]
        .as_array()
        .context("codes")?
        .iter()
        .flat_map(|frame| frame.as_array().into_iter().flatten())
        .map(|value| i32::try_from(value.as_i64().context("code")?).context("code"))
        .collect::<Result<Vec<_>>>()?;
    let expected = doc["frames"]
        .as_array()
        .context("frames")?
        .iter()
        .map(|frame| {
            frame["raw_logits"]
                .as_array()
                .context("raw logits")?
                .iter()
                .map(|value| value.as_f64().context("logit").map(|v| v as f32))
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(codes.len().is_multiple_of(super::BOOKS), "trace code rows");
    let text_rows = prompt.len();
    let audio = codes.len() / super::BOOKS;
    ensure!(expected.len() == audio + 1, "trace EOS row");
    let runtime = RuntimeDir::with_prefix("n8-teacher-eos")?;
    let mut model =
        super::Breeze::load_for_generation(&weights, &runtime.0, 0, text_rows, audio + 1)?;
    model.set_graph(false);
    let projected = model.text(&prompt, super::TextPlant::Nominal)?;
    let positions = super::Positions {
        text: (0..text_rows).collect(),
        audio: (text_rows..text_rows + audio).collect(),
        eos: Vec::new(),
        seq: text_rows + audio,
    };
    let logits = model.backbone(&projected, &positions, &codes, false)?;
    let sampling = crate::sampling::Sampling::new(0.9, 50, 1.0, 1.0)?;
    let mut worst_row = 0.0f32;
    let mut worst_eos = 0.0f32;
    let mut worst_probability = 0.0f64;
    let mut worst_transform = 0.0f32;
    for (frame, expected) in expected.iter().enumerate() {
        let start = (text_rows - 1 + frame) * super::BB_VOCAB;
        let row = &logits[start..start + super::BB_VOCAB];
        ensure!(row.len() == expected.len(), "trace vocabulary");
        let row_max = row
            .iter()
            .zip(expected)
            .map(|(got, want)| (got - want).abs())
            .fold(0.0f32, f32::max);
        let eos_max = (row[2051] - expected[2051]).abs();
        let probabilities = sampling.probabilities(row, &[], (2048, 2050), Some(2051))?;
        let publisher_probability = doc["frames"][frame]["eos_top_k_probability"]
            .as_f64()
            .context("publisher probability")?;
        let probability_max = (f64::from(probabilities[2051]) - publisher_probability).abs();
        super::copy_h2d(
            &model.k,
            &[frame as u64],
            &mut model.buf.sample_counters.slice_mut(0..1),
        )?;
        super::sample_rows(
            &model.k,
            &model.buf.d,
            &mut model.buf.probabilities,
            &mut model.buf.picked,
            &mut model.buf.backbone_history,
            &model.buf.sample_counters,
            super::SampleRequest {
                source_start: start,
                picked_start: 0,
                rows: 1,
                vocab: super::BB_VOCAB,
                sampling,
                seed: 42,
                stream: 0,
                counter_index: 0,
                allow: 2051,
                repetition: false,
            },
        )?;
        let gpu = model
            .k
            .stream
            .clone_dtoh(&model.buf.probabilities.slice(..super::BB_VOCAB))?;
        model.k.stream.synchronize()?;
        let transform_max = gpu
            .iter()
            .zip(&probabilities)
            .map(|(got, want)| (got - want).abs())
            .fold(0.0f32, f32::max);
        ensure!(
            row_max <= row_limit,
            "teacher row {frame} max={row_max} bar={row_limit}"
        );
        ensure!(
            eos_max <= eos_limit,
            "teacher EOS {frame} max={eos_max} bar={eos_limit}"
        );
        ensure!(
            probability_max <= probability_limit,
            "teacher EOS probability {frame} max={probability_max} bar={probability_limit}"
        );
        ensure!(
            transform_max <= TRANSFORM_MAX,
            "CUDA distribution {frame} max={transform_max}"
        );
        worst_row = worst_row.max(row_max);
        worst_eos = worst_eos.max(eos_max);
        worst_probability = worst_probability.max(probability_max);
        worst_transform = worst_transform.max(transform_max);
    }
    println!(
        "BREEZE_TEACHER_EOS PASS frames={} row_max={} eos_logit_max={} eos_prob_max={} transform_max={} thresholds={}/{}/{}/{}",
        expected.len(),
        worst_row,
        worst_eos,
        worst_probability,
        worst_transform,
        row_limit,
        eos_limit,
        probability_limit,
        TRANSFORM_MAX
    );
    Ok(())
}

#[test]
fn depth_sample_counters_are_disjoint_across_frames() {
    let mut seen = std::collections::BTreeSet::new();
    for frame in 0..750 {
        for head in 0..super::HEAD_N {
            let counter = super::depth_sample_counter(frame) + head as u64;
            assert!(seen.insert(counter), "duplicate frame={frame} head={head}");
        }
    }
    assert_eq!(seen.len(), 750 * super::HEAD_N);
}

#[test]
fn generation_geometry_spans_fixture_limits_and_position_bound() -> Result<()> {
    let generation = super::generation_geometry(3, 750)?;
    ensure!(
        generation.frames == 750 && generation.backbone == 753,
        "750 frames"
    );
    ensure!(generation.frames > 256, "fixture limits");
    let bounded = super::generation_geometry(652, 1500)?;
    ensure!(
        bounded.frames == 1396 && bounded.backbone == 2048,
        "position bound"
    );
    ensure!(
        super::generation_geometry(2048, 750).is_err(),
        "no audio positions"
    );
    ensure!(
        super::generation_geometry(3, 0).is_err(),
        "zero generation limit"
    );
    Ok(())
}

fn position_zero(table: &[bf16], dim: usize) -> Result<()> {
    ensure!(table.len() >= dim, "rope table");
    for d in 0..dim / 2 {
        ensure!(table[d] == bf16::ONE, "rope cos");
        ensure!(table[dim / 2 + d] == bf16::ZERO, "rope sin");
    }
    Ok(())
}

fn audio_code(frame: usize, book: usize) -> Result<i32> {
    let value = frame
        .checked_mul(17)
        .and_then(|n| n.checked_add(book.checked_mul(13)?))
        .and_then(|n| n.checked_add(3))
        .context("code")?;
    i32::try_from(value % 2047).context("code")
}

fn synthesize(frames: usize) -> Result<Vec<i32>> {
    let mut codes = Vec::with_capacity(frames * super::BOOKS);
    for frame in 0..frames {
        for book in 0..super::BOOKS {
            codes.push(audio_code(frame, book)?);
        }
    }
    Ok(codes)
}

fn i32_tensor(tensors: &SafeTensors<'_>, name: &str) -> Result<(Vec<usize>, Vec<i32>)> {
    let view = tensors
        .tensor(name)
        .with_context(|| format!("Runner FAIL missing {name}"))?;
    ensure!(view.dtype() == Dtype::I32, "Runner FAIL {name} dtype");
    let count = view.shape().iter().product::<usize>();
    ensure!(view.data().len() == count * 4, "Runner FAIL {name} bytes");
    let mut values = Vec::with_capacity(count);
    for chunk in view.data().as_chunks::<4>().0 {
        values.push(i32::from_le_bytes(*chunk));
    }
    Ok((view.shape().to_vec(), values))
}

fn maybe_i32(tensors: &SafeTensors<'_>, name: &str) -> Result<Option<(Vec<usize>, Vec<i32>)>> {
    if tensors.names().contains(&name) {
        Ok(Some(i32_tensor(tensors, name)?))
    } else {
        Ok(None)
    }
}

fn shape_ok(shape: &[usize], seq: usize) -> bool {
    (shape.len() == 1 && shape[0] == seq) || (shape.len() == 2 && shape[0] == 1 && shape[1] == seq)
}

fn load_sequence(path: &Path) -> Result<Sequence> {
    let bytes = std::fs::read(path).context("Runner FAIL inputs")?;
    let tensors = SafeTensors::deserialize(&bytes).context("Runner FAIL inputs")?;
    let (id_shape, ids) = i32_tensor(&tensors, "input_ids")?;
    ensure!(
        id_shape.len() == 2 && id_shape[0] == 1,
        "Runner FAIL input_ids shape"
    );
    let seq = id_shape[1];
    ensure!(ids.len() == seq && seq > 0, "Runner FAIL input_ids length");
    if let Some((mask_shape, mask)) = maybe_i32(&tensors, "attention_mask")? {
        ensure!(
            shape_ok(&mask_shape, seq) && mask.len() == seq,
            "Runner FAIL attention_mask"
        );
        ensure!(
            mask.iter().all(|value| *value != 0),
            "Runner FAIL attention mask zero"
        );
    }
    let mut text = Vec::new();
    let mut audio = Vec::new();
    let mut eos = Vec::new();
    if let Some((mask_shape, mask)) = maybe_i32(&tensors, "text_ids_mask")? {
        ensure!(
            shape_ok(&mask_shape, seq) && mask.len() == seq,
            "Runner FAIL text_ids_mask"
        );
        for (index, (&flag, &id)) in mask.iter().zip(&ids).enumerate() {
            if flag != 0 {
                ensure!(
                    id != super::AUDIO && id != super::AUDIO_EOS,
                    "Runner FAIL text id {id}"
                );
                text.push(index);
            } else if id == super::AUDIO {
                ensure!(index > 0, "Runner FAIL audio at 0");
                audio.push(index);
            } else if id == super::AUDIO_EOS {
                eos.push(index);
            } else {
                bail!("Runner FAIL position {index} id {id}");
            }
        }
    } else {
        for (index, &id) in ids.iter().enumerate() {
            if id == super::AUDIO {
                ensure!(index > 0, "Runner FAIL audio at 0");
                audio.push(index);
            } else if id == super::AUDIO_EOS {
                eos.push(index);
            } else {
                text.push(index);
            }
        }
    }
    let (len_shape, len_values) = i32_tensor(&tensors, "text_ids_len")?;
    ensure!(
        len_shape.is_empty() || len_shape.len() == 1,
        "Runner FAIL text_ids_len"
    );
    let len_sum: i64 = len_values.iter().map(|value| i64::from(*value)).sum();
    ensure!(
        len_sum == i64::try_from(text.len())?,
        "Runner FAIL text_ids_len sum"
    );
    let codes = if let Some((value_shape, values)) = maybe_i32(&tensors, "input_values")? {
        ensure!(
            value_shape.len() == 3
                && value_shape[0] == 1
                && value_shape[1] == audio.len()
                && value_shape[2] == super::BOOKS,
            "Runner FAIL input_values shape"
        );
        ensure!(
            values.len() == audio.len() * super::BOOKS,
            "Runner FAIL input_values length"
        );
        for frame in 0..audio.len() {
            for book in 0..super::BOOKS {
                ensure!(
                    values[frame * super::BOOKS + book] == audio_code(frame, book)?,
                    "Runner FAIL input_values code"
                );
            }
        }
        values
    } else {
        synthesize(audio.len())?
    };
    Ok(Sequence {
        ids,
        text,
        audio,
        eos,
        codes,
    })
}

fn expect_layout(seq: &Sequence, text: usize, frames: usize) -> Result<()> {
    ensure!(seq.ids.len() == text + frames, "Runner FAIL seq");
    ensure!(
        seq.text == (0..text).collect::<Vec<_>>(),
        "Runner FAIL text positions"
    );
    ensure!(
        seq.audio == (text..text + frames).collect::<Vec<_>>(),
        "Runner FAIL audio positions"
    );
    ensure!(seq.eos.is_empty(), "Runner FAIL eos");
    ensure!(
        seq.audio.iter().all(|&pos| seq.ids[pos] == super::AUDIO),
        "Runner FAIL audio id"
    );
    ensure!(
        seq.codes.len() == frames * super::BOOKS,
        "Runner FAIL codes"
    );
    Ok(())
}

fn text_ids(seq: &Sequence) -> Result<Vec<u32>> {
    let mut out = Vec::with_capacity(seq.text.len());
    for &pos in &seq.text {
        let id = seq.ids[pos];
        ensure!(id >= 0, "Runner FAIL text id {id}");
        out.push(u32::try_from(id)?);
    }
    Ok(out)
}

fn depth_codes(codes: &[i32], frames: usize) -> Result<Vec<i32>> {
    ensure!(
        codes.len() == frames * super::BOOKS,
        "Runner FAIL code length"
    );
    let mut out = vec![0i32; frames * super::DP_ROWS];
    for frame in 0..frames {
        for book in 0..super::HEAD_N {
            out[frame * super::DP_ROWS + book + 1] = codes[frame * super::BOOKS + book];
        }
    }
    Ok(out)
}

fn cond_rows(hidden: &[f32], audio: &[usize]) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(audio.len() * super::BB_H);
    for &pos in audio {
        ensure!(pos > 0, "Runner FAIL audio at 0");
        let start = (pos - 1) * super::BB_H;
        let end = start + super::BB_H;
        ensure!(end <= hidden.len(), "Runner FAIL cond row");
        out.extend_from_slice(&hidden[start..end]);
    }
    Ok(out)
}

fn tensor_f32(path: &Path, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    tensor_values(path, name, shape, false)
}

fn tensor_values(path: &Path, name: &str, shape: &[usize], neginf: bool) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).with_context(|| format!("Runner FAIL read {name}"))?;
    let tensors = SafeTensors::deserialize(&bytes).context("Runner FAIL safetensors")?;
    let view = tensors
        .tensor(name)
        .with_context(|| format!("Runner FAIL missing {name}"))?;
    ensure!(view.dtype() == Dtype::F32, "Runner FAIL {name} dtype");
    ensure!(view.shape() == shape, "Runner FAIL {name} shape");
    let count = shape.iter().product::<usize>();
    ensure!(view.data().len() == count * 4, "Runner FAIL {name} bytes");
    let mut values = Vec::with_capacity(count);
    for chunk in view.data().as_chunks::<4>().0 {
        values.push(f32::from_le_bytes(*chunk));
    }
    let valid = if neginf {
        values.iter().all(|value| score_ok(*value))
    } else {
        values.iter().all(|value| value.is_finite())
    };
    ensure!(valid, "Runner FAIL non-finite reference {name}");
    Ok(values)
}

fn difference(actual: &[f32], expected: &[f32]) -> Result<(f64, f64)> {
    crate::verify::max_abs_rmse("breeze.difference", actual, expected)
}

fn report(bar: &GateBar, max_abs: f64, rmse: f64) -> GateStatus {
    let bar_max = 10.0 * bar.tau_max;
    let bar_rmse = 10.0 * bar.tau_rmse;
    let detect = if bar.nominal {
        "nominal"
    } else if bar.rmse_detect {
        "rmse"
    } else {
        "both"
    };
    let status = if bar.nominal {
        if max_abs <= bar.tau_max && rmse <= bar.tau_rmse {
            GateStatus::Pass
        } else {
            GateStatus::Defect
        }
    } else if bar.rmse_detect {
        if rmse >= bar_rmse {
            GateStatus::Pass
        } else {
            GateStatus::ProtocolFail
        }
    } else if max_abs >= bar_max && rmse >= bar_rmse {
        GateStatus::Pass
    } else {
        GateStatus::ProtocolFail
    };
    println!(
        "METRIC tensor={} plant={} bar_source={} max_abs={max_abs:?} rmse={rmse:?} tau_max_abs={:?} tau_rmse={:?} bar_max_abs={bar_max:?} bar_rmse={bar_rmse:?} detect={detect} status={}",
        bar.tensor,
        bar.plant,
        bar.source,
        bar.tau_max,
        bar.tau_rmse,
        status.label()
    );
    status
}

fn arm(actual: &[f32], expected: &[f32], bar: &GateBar) -> Result<GateStatus> {
    let (max_abs, rmse) = difference(actual, expected)?;
    Ok(report(bar, max_abs, rmse))
}

fn record(status: GateStatus, defect: &mut bool, protocol: &mut bool) {
    match status {
        GateStatus::Pass => {}
        GateStatus::Defect => *defect = true,
        GateStatus::ProtocolFail => *protocol = true,
    }
}

fn finish_gate(defect: bool, protocol: bool) -> Result<()> {
    match (defect, protocol) {
        (false, false) => Ok(()),
        (true, false) => bail!("candidate DEFECT"),
        (false, true) => bail!("protocol FAIL"),
        (true, true) => bail!("candidate DEFECT\nprotocol FAIL"),
    }
}

#[test]
fn nominal_defect_fails_the_candidate() -> Result<()> {
    let row = [1.0f32];
    let zero = [0.0f32];
    let over = GateBar {
        tensor: "probe",
        plant: "nominal",
        source: "probe",
        tau_max: 0.0,
        tau_rmse: 0.0,
        nominal: true,
        rmse_detect: false,
    };
    let mut defect = false;
    let mut protocol = false;
    record(arm(&row, &zero, &over)?, &mut defect, &mut protocol);
    match finish_gate(defect, protocol) {
        Ok(()) => bail!("nominal defect"),
        Err(err) => ensure!(err.to_string() == "candidate DEFECT", "candidate DEFECT"),
    }
    let inside = GateBar {
        tensor: "probe",
        plant: "nominal",
        source: "probe",
        tau_max: 1.0,
        tau_rmse: 1.0,
        nominal: true,
        rmse_detect: false,
    };
    defect = false;
    protocol = false;
    record(arm(&row, &zero, &inside)?, &mut defect, &mut protocol);
    finish_gate(defect, protocol)?;
    let miss = GateBar {
        tensor: "probe",
        plant: "probe",
        source: "probe",
        tau_max: 100.0,
        tau_rmse: 100.0,
        nominal: false,
        rmse_detect: false,
    };
    defect = false;
    protocol = false;
    record(arm(&row, &zero, &miss)?, &mut defect, &mut protocol);
    match finish_gate(defect, protocol) {
        Ok(()) => bail!("control miss"),
        Err(err) => ensure!(err.to_string() == "protocol FAIL", "protocol FAIL"),
    }
    Ok(())
}

#[test]
fn n8_gemm_rows_and_rope_table() -> Result<()> {
    ensure!(super::gemm_rows(6, 1024) == 17, "gemm rows 6 1024");
    ensure!(super::gemm_rows(6, 1152) == 6, "gemm rows 6 1152");
    ensure!(super::gemm_rows(652, 1024) == 652, "gemm rows 652 1024");
    ensure!(super::gemm_rows(16, 1024) == 17, "gemm rows 16 1024");
    ensure!(super::gemm_rows(64, 1024) == 64, "gemm rows 64 1024");
    let slide = super::rope_table(
        2,
        super::TEXT_DIM,
        super::RopeLaw::Plain {
            theta: 10_000.0,
            divisor: 1.0,
        },
    )?;
    let full = super::rope_table(
        2,
        super::TEXT_DIM,
        super::RopeLaw::Plain {
            theta: 1_000_000.0,
            divisor: 8.0,
        },
    )?;
    let backbone = super::rope_table(
        2,
        super::BB_DIM,
        super::RopeLaw::Plain {
            theta: 1_000_000.0,
            divisor: 1.0,
        },
    )?;
    let depth = super::rope_table(2, super::DP_DIM, super::RopeLaw::Llama3)?;
    position_zero(&slide, super::TEXT_DIM)?;
    position_zero(&full, super::TEXT_DIM)?;
    position_zero(&backbone, super::BB_DIM)?;
    position_zero(&depth, super::DP_DIM)?;
    ensure!(slide != full, "sliding and full rope tables");
    ensure!(
        super::super::flash::window_radii(512) == (255, 256),
        "window radii"
    );
    Ok(())
}

#[test]
#[ignore = "requires GPU lease, frozen floors, and external fixtures"]
fn n8_m0_candidate() -> Result<()> {
    let weights = env_path("N8_WEIGHTS", true)?;
    let short_inputs = env_path("N8_SHORT_INPUTS", false)?;
    let short_reference = env_path("N8_SHORT_REFERENCE", false)?;
    let long_inputs = env_path("N8_LONG_INPUTS", false)?;
    let long_reference = env_path("N8_LONG_REFERENCE", false)?;
    let forced_projected_path = env_path("N8_FORCED_PROJECTED", false)?;
    let forced_hidden_path = env_path("N8_FORCED_HIDDEN", false)?;
    let forced_reference = env_path("N8_FORCED_REFERENCE", false)?;
    let slide_input_path = env_path("N8_SLIDE_INPUT", false)?;
    let slide_reference_path = env_path("N8_SLIDE_REFERENCE", false)?;
    let signal_input_path = env_path("N8_SLIDE_SIGNAL_INPUT", false)?;
    let signal_reference_path = env_path("N8_SLIDE_SIGNAL_REFERENCE", false)?;
    assert_frozen_floors()?;
    assert_slide_floors()?;
    assert_signal_floors()?;
    let short = load_sequence(&short_inputs)?;
    let long = load_sequence(&long_inputs)?;
    expect_layout(&short, 6, 2)?;
    expect_layout(&long, 652, 64)?;
    let short_projected = tensor_f32(&short_reference, "projected_text", &[1, 6, 2048])?;
    let long_projected = tensor_f32(&long_reference, "projected_text", &[1, 652, 2048])?;
    let forced_projected = tensor_f32(&forced_projected_path, "projected_text", &[1, 652, 2048])?;
    let forced_hidden = tensor_f32(&forced_hidden_path, "backbone_hidden", &[1, 716, 2048])?;
    let forced_backbone = tensor_f32(&forced_reference, "backbone_logits", &[1, 716, 2052])?;
    let forced_depth = tensor_f32(&forced_reference, "depth_logits", &[64, 15, 2051])?;
    let slide_input = tensor_f32(&slide_input_path, "sliding_input", &[1, 652, 1152])?;
    let slide_hidden = tensor_f32(&slide_reference_path, "sliding_hidden", &[1, 652, 1152])?;
    let signal_input = tensor_f32(&signal_input_path, "sliding_input", &[1, 652, 1152])?;
    let signal_hidden = tensor_f32(&signal_reference_path, "sliding_hidden", &[1, 652, 1152])?;
    let short_text = text_ids(&short)?;
    let long_text = text_ids(&long)?;
    let positions = super::Positions {
        text: long.text.clone(),
        audio: long.audio.clone(),
        eos: long.eos.clone(),
        seq: long.ids.len(),
    };
    let cond = cond_rows(&forced_hidden, &long.audio)?;
    let depth_ids = depth_codes(&long.codes, long.audio.len())?;
    let runtime = RuntimeDir::create()?;
    let mut model = super::Breeze::load(&weights, &runtime.0)?;
    model.set_graph(false);
    println!("weight_bytes={}", model.weight_bytes);
    let mut defect = false;
    let mut protocol = false;
    record(
        arm(
            &model.text(&short_text, super::TextPlant::Nominal)?,
            &short_projected,
            &SHORT_NOMINAL,
        )?,
        &mut defect,
        &mut protocol,
    );
    record(
        arm(
            &model.text(&short_text, super::TextPlant::RopeOmitted)?,
            &short_projected,
            &SHORT_ROPE,
        )?,
        &mut defect,
        &mut protocol,
    );
    record(
        arm(
            &model.text(&long_text, super::TextPlant::Nominal)?,
            &long_projected,
            &LONG_NOMINAL,
        )?,
        &mut defect,
        &mut protocol,
    );
    record(
        arm(
            &model.sliding_layer(&slide_input, super::TextPlant::Nominal)?,
            &slide_hidden,
            &SLIDE_NOMINAL,
        )?,
        &mut defect,
        &mut protocol,
    );
    record(
        arm(
            &model.sliding_layer(&signal_input, super::TextPlant::Nominal)?,
            &signal_hidden,
            &SIGNAL_NOMINAL,
        )?,
        &mut defect,
        &mut protocol,
    );
    record(
        arm(
            &model.sliding_layer(&signal_input, super::TextPlant::WindowIgnored)?,
            &signal_hidden,
            &SIGNAL_IGNORED,
        )?,
        &mut defect,
        &mut protocol,
    );
    record(
        arm(
            &model.backbone(&forced_projected, &positions, &long.codes, false)?,
            &forced_backbone,
            &FORCED_BB_NOMINAL,
        )?,
        &mut defect,
        &mut protocol,
    );
    record(
        arm(
            &model.backbone(&forced_projected, &positions, &long.codes, true)?,
            &forced_backbone,
            &FORCED_BB_AUDIO,
        )?,
        &mut defect,
        &mut protocol,
    );
    record(
        arm(
            &model.depth(&cond, &depth_ids, long.audio.len(), false)?,
            &forced_depth,
            &FORCED_DP_NOMINAL,
        )?,
        &mut defect,
        &mut protocol,
    );
    record(
        arm(
            &model.depth(&cond, &depth_ids, long.audio.len(), true)?,
            &forced_depth,
            &FORCED_DP_HEAD,
        )?,
        &mut defect,
        &mut protocol,
    );
    let _ = std::io::Write::flush(&mut std::io::stdout());
    finish_gate(defect, protocol)?;
    Ok(())
}

fn score_ok(value: f32) -> bool {
    !value.is_nan() && !(value.is_infinite() && value.is_sign_positive())
}

fn json_i32(value: &Value) -> Result<i32> {
    let number = value.as_i64().context("Runner FAIL fixture int")?;
    i32::try_from(number).context("Runner FAIL fixture int")
}

fn m1_prompt() -> [u32; M1_TEXT] {
    [2, 262_146, 9_259, 699, 506, 20_015, 236_761]
}

fn selected<'a>(doc: &'a Value, name: &str) -> Result<&'a Value> {
    let controls = doc["controls"].as_array().context("Runner FAIL controls")?;
    controls
        .iter()
        .find(|item| {
            item["name"].as_str() == Some(name) && item["measured"].as_bool() == Some(true)
        })
        .with_context(|| format!("Runner FAIL control {name}"))
}

fn forced_codes(doc: &Value) -> Result<Vec<i32>> {
    let frames = doc["fixture"]["forced_frames"]
        .as_array()
        .context("Runner FAIL frames")?;
    ensure!(frames.len() == M1_STEPS, "Runner FAIL frames");
    let mut codes = Vec::with_capacity(M1_STEPS * super::BOOKS);
    for (step, frame) in frames.iter().enumerate() {
        let row = frame.as_array().context("Runner FAIL frame")?;
        ensure!(row.len() == super::BOOKS, "Runner FAIL frame");
        for item in row {
            let code = json_i32(item)?;
            ensure!(
                (0..super::CODEBOOK).contains(&code),
                "Runner FAIL code {code}"
            );
            codes.push(code);
        }
        ensure!(
            codes[step * super::BOOKS] == M1_IDS[step],
            "Runner FAIL code0"
        );
    }
    ensure!(codes[2 * super::BOOKS + 1] == 621, "Runner FAIL plant code");
    Ok(codes)
}

fn assert_m1_ids(doc: &Value) -> Result<()> {
    let rows = doc["id_gate"]["backbone"]
        .as_array()
        .context("Runner FAIL backbone ids")?;
    ensure!(rows.len() == M1_STEPS, "Runner FAIL backbone ids");
    for (step, row) in rows.iter().enumerate() {
        ensure!(
            row["step"].as_u64() == Some(step as u64),
            "Runner FAIL step"
        );
        ensure!(
            row["assert_id"].as_bool() == Some(true),
            "Runner FAIL assert"
        );
        for arm in ["4090_a", "4090_b", "a4000", "cpu"] {
            ensure!(
                row["ids"][arm].as_i64() == Some(i64::from(M1_IDS[step])),
                "Runner FAIL backbone id"
            );
        }
    }
    ensure!(
        doc["id_gate"]["depth_assert_count"].as_u64() == Some(24),
        "Runner FAIL depth assert count"
    );
    ensure!(
        doc["id_gate"]["depth_positions"].as_u64() == Some(60),
        "Runner FAIL depth positions"
    );
    Ok(())
}

fn lock_m1_bits() -> Result<()> {
    ensure!(
        M1_BB_MAX.to_bits() == 0x3fd0_0000_0000_0000,
        "m1 backbone max_abs bits"
    );
    ensure!(
        M1_BB_RMSE.to_bits() == 0x3fa4_2458_4000_0000,
        "m1 backbone rmse bits"
    );
    ensure!(
        M1_DP_MAX.to_bits() == 0x3fd8_0000_0000_0000,
        "m1 depth max_abs bits"
    );
    ensure!(
        M1_DP_RMSE.to_bits() == 0x3fa9_bc44_c000_0000,
        "m1 depth rmse bits"
    );
    Ok(())
}

fn assert_m1_fixture(doc: &Value) -> Result<()> {
    ensure!(
        doc["schema"].as_str() == Some("n8-m1-forced-v1"),
        "Runner FAIL schema"
    );
    ensure!(
        doc["candidate_run"].as_bool() == Some(false),
        "Runner FAIL candidate_run"
    );
    ensure!(
        doc["supersedes"].as_str()
            == Some("floors.json n8-m1-greedy-v1 rejected 2026-11-09T04:25:37Z"),
        "Runner FAIL supersedes"
    );
    let prompt = doc["fixture"]["prompt_ids"]
        .as_array()
        .context("Runner FAIL prompt")?;
    ensure!(prompt.len() == M1_TEXT, "Runner FAIL prompt");
    for (got, want) in prompt.iter().zip(m1_prompt()) {
        ensure!(got.as_u64() == Some(u64::from(want)), "Runner FAIL prompt");
    }
    ensure!(
        doc["fixture"]["text_len"].as_u64() == Some(M1_TEXT as u64),
        "Runner FAIL text_len"
    );
    ensure!(
        doc["fixture"]["max_new_tokens"].as_u64() == Some(M1_STEPS as u64),
        "Runner FAIL steps"
    );
    ensure!(
        doc["fixture"]["do_sample"].as_bool() == Some(false),
        "Runner FAIL do_sample"
    );
    ensure!(
        doc["fixture"]["depth_decoder_do_sample"].as_bool() == Some(false),
        "Runner FAIL depth sample"
    );
    ensure!(
        doc["fixture"]["output_audio"].as_bool() == Some(false),
        "Runner FAIL output_audio"
    );
    ensure!(
        doc["fixture"]["cfg_scale"]
            .as_f64()
            .is_some_and(|value| value.to_bits() == 1.0f64.to_bits()),
        "Runner FAIL cfg_scale"
    );
    Ok(())
}

fn assert_m1_counts(doc: &Value) -> Result<()> {
    ensure!(
        doc["tensors"]["backbone_scores"]["neginf_count"].as_u64() == Some(12),
        "Runner FAIL neginf"
    );
    ensure!(
        doc["tensors"]["depth_scores"]["neginf_count"].as_u64() == Some(180),
        "Runner FAIL neginf"
    );
    ensure!(
        doc["tensors"]["backbone_scores"]["finite_count"].as_u64() == Some(8196),
        "Runner FAIL finite"
    );
    ensure!(
        doc["tensors"]["depth_scores"]["finite_count"].as_u64() == Some(122_880),
        "Runner FAIL finite"
    );
    Ok(())
}

fn assert_m1_controls(doc: &Value) -> Result<()> {
    let audio = selected(doc, "audio_embedding_row")?;
    ensure!(
        audio["tensor"].as_str() == Some("backbone_scores"),
        "Runner FAIL audio control"
    );
    ensure!(
        audio["selection"].as_str() == Some(AUDIO_SCAN),
        "Runner FAIL audio scan"
    );
    ensure!(
        audio["selected"]["frame"].as_u64() == Some(2),
        "Runner FAIL plant frame"
    );
    ensure!(
        audio["selected"]["book"].as_u64() == Some(1),
        "Runner FAIL plant book"
    );
    ensure!(
        audio["selected"]["code"].as_u64() == Some(621),
        "Runner FAIL plant code"
    );
    ensure!(
        audio["selected"]["planted_code"].as_u64() == Some(622),
        "Runner FAIL planted code"
    );
    ensure!(
        audio["selected"]["affected_step"].as_u64() == Some(3),
        "Runner FAIL affected step"
    );
    ensure!(
        audio["selected"]["exceeds_10x"].as_bool() == Some(true),
        "Runner FAIL audio 10x"
    );
    let depth = selected(doc, "depth_head_codebook")?;
    ensure!(
        depth["tensor"].as_str() == Some("depth_scores"),
        "Runner FAIL depth control"
    );
    ensure!(depth["selection"].is_null(), "Runner FAIL depth selection");
    ensure!(
        depth["selected"]["step"].as_u64() == Some(0),
        "Runner FAIL depth step"
    );
    ensure!(
        depth["selected"]["reads_head"].as_u64() == Some(1),
        "Runner FAIL depth head"
    );
    ensure!(
        depth["selected"]["exceeds_10x"].as_bool() == Some(true),
        "Runner FAIL depth 10x"
    );
    Ok(())
}

fn assert_m1_floors(text: &str, doc: &Value) -> Result<Vec<i32>> {
    lock_m1_bits()?;
    assert_m1_fixture(doc)?;
    check_shapes(
        doc,
        &[
            (
                "backbone_scores",
                &[M1_STEPS as u64, super::BB_VOCAB as u64],
            ),
            (
                "depth_scores",
                &[
                    M1_STEPS as u64,
                    super::HEAD_N as u64,
                    super::CODEBOOK as u64,
                ],
            ),
        ],
    )?;
    check_tau(
        text,
        doc,
        "backbone_scores",
        M1_BB_MAX,
        M1_BB_RMSE,
        M1_BB_RMSE_TEXT,
    )?;
    check_tau(
        text,
        doc,
        "depth_scores",
        M1_DP_MAX,
        M1_DP_RMSE,
        M1_DP_RMSE_TEXT,
    )?;
    assert_m1_counts(doc)?;
    assert_m1_controls(doc)?;
    assert_m1_ids(doc)?;
    ensure!(
        doc["id_gate"]["free_run"]["role"].as_str() == Some("measurement only; not a tau"),
        "Runner FAIL free run"
    );
    ensure!(
        doc["id_gate"]["free_run"]["near_tie"].as_str() == Some(NEAR_TIE),
        "Runner FAIL near tie"
    );
    ensure!(
        doc["id_gate"]["free_run"]["candidate_rule"].as_str() == Some(FREE_RULE),
        "Runner FAIL free-run rule"
    );
    forced_codes(doc)
}

fn mask_reserved(scores: &mut [f32], vocab: usize) -> Result<()> {
    ensure!(
        vocab >= RESERVED_END && scores.len().is_multiple_of(vocab),
        "Runner FAIL vocab"
    );
    let rows = scores.len() / vocab;
    for row in 0..rows {
        for class in RESERVED_START..RESERVED_END {
            scores[row * vocab + class] = f32::NEG_INFINITY;
        }
    }
    Ok(())
}

fn require_mask(scores: &[f32], vocab: usize, neginf: usize) -> Result<()> {
    ensure!(scores.len().is_multiple_of(vocab), "Runner FAIL vocab");
    let mut seen = 0usize;
    for (index, &value) in scores.iter().enumerate() {
        ensure!(score_ok(value), "Runner FAIL non-finite reference");
        let reserved = (RESERVED_START..RESERVED_END).contains(&(index % vocab));
        if reserved {
            ensure!(value.is_infinite(), "Runner FAIL reference mask");
            seen += 1;
        } else {
            ensure!(value.is_finite(), "Runner FAIL reference mask");
        }
    }
    ensure!(seen == neginf, "Runner FAIL neginf count");
    Ok(())
}

fn finite_cells(actual: &[f32], expected: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
    ensure!(actual.len() == expected.len(), "Runner FAIL element count");
    let mut got = Vec::new();
    let mut want = Vec::new();
    for (&left, &right) in actual.iter().zip(expected) {
        ensure!(score_ok(left), "Runner FAIL non-finite candidate");
        ensure!(score_ok(right), "Runner FAIL non-finite reference");
        ensure!(
            left.is_infinite() == right.is_infinite(),
            "Runner FAIL mask"
        );
        if left.is_finite() {
            got.push(left);
            want.push(right);
        }
    }
    ensure!(!got.is_empty(), "Runner FAIL empty tensor");
    Ok((got, want))
}

fn score_masked(
    actual: &[f32],
    expected: &[f32],
    bar: &GateBar,
    finite: usize,
) -> Result<GateStatus> {
    let (got, want) = finite_cells(actual, expected)?;
    ensure!(got.len() == finite, "Runner FAIL finite count");
    arm(&got, &want, bar)
}

fn score_row(scores: &[f32], index: usize, vocab: usize) -> Result<&[f32]> {
    let start = index * vocab;
    let end = start + vocab;
    ensure!(end <= scores.len(), "Runner FAIL score row");
    Ok(&scores[start..end])
}

fn top2(row: &[f32]) -> Result<(usize, f64)> {
    let mut best_at = None;
    let mut best = f32::NEG_INFINITY;
    let mut second = f32::NEG_INFINITY;
    for (index, &value) in row.iter().enumerate() {
        ensure!(score_ok(value), "Runner FAIL non-finite score");
        if !value.is_finite() {
            continue;
        }
        if best_at.is_none() || value > best {
            second = best;
            best = value;
            best_at = Some(index);
        } else if value > second {
            second = value;
        }
    }
    let id = best_at.context("Runner FAIL finite scores")?;
    ensure!(second.is_finite(), "Runner FAIL finite scores");
    Ok((id, f64::from(best) - f64::from(second)))
}

fn agreed_id(rows: &[&[f32]], tau: f64) -> Result<Option<i32>> {
    ensure!(rows.len() == 4, "Runner FAIL arms");
    let mut ids = [0i32; 4];
    let mut min_margin = f64::INFINITY;
    for (slot, row) in rows.iter().enumerate() {
        let (id, margin) = top2(row)?;
        ids[slot] = i32::try_from(id)?;
        min_margin = min_margin.min(margin);
    }
    if ids.iter().any(|id| *id != ids[0]) {
        ensure!(min_margin <= tau, "Runner FAIL id disagree");
        return Ok(None);
    }
    if min_margin > tau {
        Ok(Some(ids[0]))
    } else {
        Ok(None)
    }
}

struct ArmScores {
    backbone: Vec<f32>,
    depth: Vec<f32>,
}

fn load_arm(path: &Path, backbone: &[usize], depth: &[usize]) -> Result<ArmScores> {
    Ok(ArmScores {
        backbone: tensor_values(path, "backbone_scores", backbone, true)?,
        depth: tensor_values(path, "depth_scores", depth, true)?,
    })
}

fn backbone_ids(arms: &[ArmScores; 4]) -> Result<[i32; M1_STEPS]> {
    let mut ids = [0i32; M1_STEPS];
    for step in 0..M1_STEPS {
        let rows = [
            score_row(&arms[0].backbone, step, super::BB_VOCAB)?,
            score_row(&arms[1].backbone, step, super::BB_VOCAB)?,
            score_row(&arms[2].backbone, step, super::BB_VOCAB)?,
            score_row(&arms[3].backbone, step, super::BB_VOCAB)?,
        ];
        let id = agreed_id(&rows, M1_BB_MAX)?.context("Runner FAIL backbone margin")?;
        ensure!(id == M1_IDS[step], "Runner FAIL backbone id");
        ids[step] = id;
    }
    Ok(ids)
}

fn depth_asserted(arms: &[ArmScores; 4]) -> Result<Vec<(usize, i32)>> {
    let vocab = super::CODEBOOK as usize;
    let mut out = Vec::new();
    for index in 0..M1_STEPS * super::HEAD_N {
        let rows = [
            score_row(&arms[0].depth, index, vocab)?,
            score_row(&arms[1].depth, index, vocab)?,
            score_row(&arms[2].depth, index, vocab)?,
            score_row(&arms[3].depth, index, vocab)?,
        ];
        if let Some(id) = agreed_id(&rows, M1_DP_MAX)? {
            out.push((index, id));
        }
    }
    ensure!(out.len() == 24, "Runner FAIL depth assert count");
    Ok(out)
}

fn next_scores(logits: &[f32], seq: usize) -> Result<Vec<f32>> {
    let vocab = super::BB_VOCAB;
    ensure!(logits.len() == seq * vocab, "Runner FAIL logits");
    let start = (M1_TEXT - 1) * vocab;
    let end = seq * vocab;
    ensure!(end - start == M1_STEPS * vocab, "Runner FAIL score rows");
    let mut scores = logits[start..end].to_vec();
    mask_reserved(&mut scores, vocab)?;
    Ok(scores)
}

fn backbone_scores(
    model: &mut super::Breeze,
    projected: &[f32],
    codes: &[i32],
) -> Result<Vec<f32>> {
    let seq = M1_TEXT + M1_AUDIO;
    let positions = super::Positions {
        text: (0..M1_TEXT).collect(),
        audio: (M1_TEXT..seq).collect(),
        eos: Vec::new(),
        seq,
    };
    ensure!(
        codes.len() == M1_AUDIO * super::BOOKS,
        "Runner FAIL audio codes"
    );
    let logits = model.backbone(projected, &positions, codes, false)?;
    next_scores(&logits, seq)
}

fn plant_audio(codes: &[i32]) -> Result<Vec<i32>> {
    let index = 2 * super::BOOKS + 1;
    ensure!(index < codes.len(), "Runner FAIL plant");
    ensure!(codes[index] == 621, "Runner FAIL plant code");
    let mut planted = codes.to_vec();
    planted[index] = 622;
    Ok(planted)
}

fn depth_scores(
    model: &mut super::Breeze,
    hidden: &[f32],
    frames: &[i32],
    plant: bool,
) -> Result<Vec<f32>> {
    let ids = depth_codes(frames, M1_STEPS)?;
    let mut scores = model.depth(hidden, &ids, M1_STEPS, plant)?;
    mask_reserved(&mut scores, super::CODEBOOK as usize)?;
    Ok(scores)
}

fn greedy_scores(
    model: &mut super::Breeze,
    projected: &[f32],
    hidden: &[f32],
    frames: &[i32],
    plant_audio_row: bool,
    plant_head: bool,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let fed_src = &frames[..M1_AUDIO * super::BOOKS];
    let fed = if plant_audio_row {
        plant_audio(fed_src)?
    } else {
        fed_src.to_vec()
    };
    let (mut backbone, mut depth) =
        model.greedy_decode(projected, hidden, M1_TEXT, &fed, frames, plant_head)?;
    mask_reserved(&mut backbone, super::BB_VOCAB)?;
    mask_reserved(&mut depth, super::CODEBOOK as usize)?;
    Ok((backbone, depth))
}

fn note_equiv(name: &str, decode: &[f32], prefill: &[f32]) -> Result<()> {
    let (got, want) = finite_cells(decode, prefill)?;
    let (max_abs, rmse) = difference(&got, &want)?;
    println!(
        "EQUIV tensor={name} cells={} max_abs={max_abs} rmse={rmse}",
        got.len()
    );
    ensure!(max_abs == 0.0 && rmse == 0.0, "bit identity");
    Ok(())
}

fn note_id(tensor: &str, place: &str, row: &[f32], expected: i32, defect: &mut bool) -> Result<()> {
    let (id, margin) = top2(row)?;
    let got = i32::try_from(id)?;
    let status = if got == expected {
        GateStatus::Pass
    } else {
        *defect = true;
        GateStatus::Defect
    };
    println!(
        "ID tensor={tensor} {place} id={got} margin={margin:?} expected={expected} status={}",
        status.label()
    );
    Ok(())
}

const AUDIO_SCAN: &str = "frames 1, 2, 0; within a frame books 0..15. First plant strictly above 10x on both metrics whose affected-step argmax changes. If none changes the argmax, the first plant strictly above 10x on both metrics.";
const NEAR_TIE: &str = "backbone step 2, 4090 margin 0, A4000 id 508, other arms id 1248";
const FREE_RULE: &str =
    "a free-run id comparison applies only where the reference margin exceeds 2x tau";

fn match_argmax(
    scores: &[f32],
    ids: &[u32],
    vocab: usize,
    tensor: &str,
    defect: &mut bool,
) -> Result<()> {
    ensure!(scores.len() == ids.len() * vocab, "Runner FAIL id count");
    for (index, &got) in ids.iter().enumerate() {
        let (host, margin) = top2(score_row(scores, index, vocab)?)?;
        let host_id = u32::try_from(host)?;
        let status = if got == host_id {
            GateStatus::Pass
        } else {
            *defect = true;
            GateStatus::Defect
        };
        println!(
            "ARGMAX tensor={tensor} index={index} id={got} host={host_id} margin={margin:?} status={}",
            status.label()
        );
    }
    Ok(())
}

fn prod_f32(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let step = (i * 17 + 3) % 251;
            (step as f32) * 0.015625 - 1.5
        })
        .collect()
}

fn prod_codes(frames: usize) -> Vec<i32> {
    (0..frames * super::BOOKS)
        .map(|i| ((i * 17 + 3) % 2047) as i32)
        .collect()
}

#[test]
#[ignore = "requires GPU lease, frozen floors, and external fixtures"]
fn n8_m1_candidate() -> Result<()> {
    ensure!(
        super::traffic(M1_TEXT, M1_AUDIO, M1_STEPS) == (36, 45_792, 262_536, 758_480),
        "m1 score traffic"
    );
    ensure!(
        super::traffic_ids(M1_TEXT, M1_AUDIO, M1_STEPS) == (33, 45_792, 256, 758_480),
        "m1 ids traffic"
    );
    ensure!(
        super::traffic(203, 63, 64) == (576, 1_106_368, 4_200_576, 12_197_120),
        "production score traffic"
    );
    ensure!(
        super::traffic_ids(203, 63, 64) == (513, 1_106_368, 4_096, 12_197_120),
        "production ids traffic"
    );
    ensure!(
        super::traffic_ids(203, 79, 80) == (641, 1_175_104, 5_120, 15_247_424),
        "counted 80-frame ids"
    );
    println!("PREDICT m1_ids drains=33 h2d=45792 d2h=256 d2d=758480 continued_d2h=64");
    println!(
        "PREDICT production_exec text=203 depth=64 audio=63 captures=1 launches=127 replay_launches=128"
    );
    println!(
        "PREDICT production_80 drains=641 h2d=1175104 d2h=5120 d2d=15247424 source_prefill=395 source_step=396 source_depth=201"
    );
    let weights = env_path("N8_WEIGHTS", true)?;
    let floors = env_path("N8_M1_FLOORS", false)?;
    let cpu_path = env_path("N8_M1_CPU", false)?;
    let repeat_a = env_path("N8_M1_4090_A", false)?;
    let repeat_b = env_path("N8_M1_4090_B", false)?;
    let a4000 = env_path("N8_M1_A4000", false)?;
    let text = std::fs::read_to_string(&floors).context("Runner FAIL floors")?;
    let doc: Value = serde_json::from_str(&text).context("Runner FAIL floors")?;
    let frames = assert_m1_floors(&text, &doc)?;
    let backbone_shape = [M1_STEPS, super::BB_VOCAB];
    let depth_shape = [M1_STEPS, super::HEAD_N, super::CODEBOOK as usize];
    let cpu_backbone = tensor_values(&cpu_path, "backbone_scores", &backbone_shape, true)?;
    let cpu_depth = tensor_values(&cpu_path, "depth_scores", &depth_shape, true)?;
    let hidden = tensor_f32(&cpu_path, "backbone_hidden", &[M1_STEPS, super::BB_H])?;
    let depth_vocab = super::CODEBOOK as usize;
    require_mask(&cpu_backbone, super::BB_VOCAB, 12)?;
    require_mask(&cpu_depth, depth_vocab, 180)?;
    let arms = [
        load_arm(&repeat_a, &backbone_shape, &depth_shape)?,
        load_arm(&repeat_b, &backbone_shape, &depth_shape)?,
        load_arm(&a4000, &backbone_shape, &depth_shape)?,
        ArmScores {
            backbone: cpu_backbone.clone(),
            depth: cpu_depth.clone(),
        },
    ];
    for arm in &arms {
        require_mask(&arm.backbone, super::BB_VOCAB, 12)?;
        require_mask(&arm.depth, depth_vocab, 180)?;
    }
    let backbone_expected = backbone_ids(&arms)?;
    let depth_expected = depth_asserted(&arms)?;
    let prompt = m1_prompt();
    let runtime = RuntimeDir::with_prefix("n8-m1")?;
    let mut model = super::Breeze::load(&weights, &runtime.0)?;
    model.set_graph(false);
    println!("weight_bytes={}", model.weight_bytes);
    let projected = model.text(&prompt, super::TextPlant::Nominal)?;
    let fed = &frames[..M1_AUDIO * super::BOOKS];
    let (nominal_backbone, nominal_depth) =
        greedy_scores(&mut model, &projected, &hidden, &frames, false, false)?;
    let prefill_backbone = backbone_scores(&mut model, &projected, fed)?;
    note_equiv("backbone_scores", &nominal_backbone, &prefill_backbone)?;
    let prefill_depth = depth_scores(&mut model, &hidden, &frames, false)?;
    note_equiv("depth_scores", &nominal_depth, &prefill_depth)?;
    let (audio_backbone, _) = greedy_scores(&mut model, &projected, &hidden, &frames, true, false)?;
    let (_, head_depth) = greedy_scores(&mut model, &projected, &hidden, &frames, false, true)?;
    model.set_pad_plant(1)?;
    let (pad_backbone, pad_depth) =
        greedy_scores(&mut model, &projected, &hidden, &frames, false, false)?;
    note_equiv("backbone_pad", &pad_backbone, &nominal_backbone)?;
    note_equiv("depth_pad", &pad_depth, &nominal_depth)?;
    model.set_pad_plant(2)?;
    let (row_backbone, row_depth) =
        greedy_scores(&mut model, &projected, &hidden, &frames, false, false)?;
    model.set_pad_plant(0)?;
    let (row_bb, row_bb_rmse) = {
        let (got, want) = finite_cells(&row_backbone, &nominal_backbone)?;
        difference(&got, &want)?
    };
    let (row_dp, row_dp_rmse) = {
        let (got, want) = finite_cells(&row_depth, &nominal_depth)?;
        difference(&got, &want)?
    };
    println!("PAD_ROW tensor=backbone_scores max_abs={row_bb} rmse={row_bb_rmse}");
    println!("PAD_ROW tensor=depth_scores max_abs={row_dp} rmse={row_dp_rmse}");
    ensure!(row_bb != 0.0, "logical row plant");
    model.set_pad_plant(3)?;
    let (depth_row_backbone, depth_row_depth) =
        greedy_scores(&mut model, &projected, &hidden, &frames, false, false)?;
    model.set_pad_plant(0)?;
    let (depth_bb, depth_bb_rmse) = {
        let (got, want) = finite_cells(&depth_row_backbone, &nominal_backbone)?;
        difference(&got, &want)?
    };
    let (depth_dp, depth_dp_rmse) = {
        let (got, want) = finite_cells(&depth_row_depth, &nominal_depth)?;
        difference(&got, &want)?
    };
    println!("PAD_ROW tensor=depth_logical_backbone max_abs={depth_bb} rmse={depth_bb_rmse}");
    println!("PAD_ROW tensor=depth_logical max_abs={depth_dp} rmse={depth_dp_rmse}");
    ensure!(depth_dp != 0.0, "depth logical row plant");
    ensure!(depth_bb == 0.0, "depth logical row backbone");
    // First graph greedy: 3 captures (prefill, depth, step), 5 launches (3 depth + 2 step).
    let graph_shapes = 3u64;
    let graph_first_launches = u64::try_from((M1_STEPS - 1) + (M1_AUDIO - 1))?;
    let graph_replay_launches = u64::try_from(1 + M1_STEPS + M1_AUDIO)?;
    model.set_graph(true);
    let text_capture = model.text(&prompt, super::TextPlant::Nominal)?;
    println!(
        "GRAPH text_capture captures={} launches={}",
        model.graph_captures(),
        model.graph_launches()
    );
    ensure!(
        model.graph_captures() == 1 && model.graph_launches() == 0,
        "text capture"
    );
    note_equiv("text_capture", &text_capture, &projected)?;
    let text_replay = model.text(&prompt, super::TextPlant::Nominal)?;
    println!(
        "GRAPH text_replay captures={} launches={}",
        model.graph_captures(),
        model.graph_launches()
    );
    ensure!(
        model.graph_captures() == 0 && model.graph_launches() == 1,
        "text replay"
    );
    note_equiv("text_replay", &text_replay, &projected)?;
    let (graph_backbone, graph_depth) =
        greedy_scores(&mut model, &projected, &hidden, &frames, false, false)?;
    println!(
        "GRAPH greedy_capture captures={} launches={}",
        model.graph_captures(),
        model.graph_launches()
    );
    ensure!(
        model.graph_captures() == graph_shapes && model.graph_launches() == graph_first_launches,
        "greedy capture"
    );
    note_equiv("backbone_graph", &graph_backbone, &nominal_backbone)?;
    note_equiv("depth_graph", &graph_depth, &nominal_depth)?;
    let (mut replay_backbone, mut replay_depth) =
        model.greedy_decode(&projected, &hidden, M1_TEXT, fed, &frames, false)?;
    let raw_backbone = replay_backbone.clone();
    let raw_depth = replay_depth.clone();
    mask_reserved(&mut replay_backbone, super::BB_VOCAB)?;
    mask_reserved(&mut replay_depth, depth_vocab)?;
    println!(
        "GRAPH greedy_replay captures={} launches={}",
        model.graph_captures(),
        model.graph_launches()
    );
    ensure!(
        model.graph_captures() == 0 && model.graph_launches() == graph_replay_launches,
        "greedy replay"
    );
    note_equiv("backbone_replay", &replay_backbone, &nominal_backbone)?;
    note_equiv("depth_replay", &replay_depth, &nominal_depth)?;
    let mut defect = false;
    let mut protocol = false;
    record(
        score_masked(&replay_backbone, &cpu_backbone, &M1_BB_NOMINAL, 8196)?,
        &mut defect,
        &mut protocol,
    );
    record(
        score_masked(&audio_backbone, &cpu_backbone, &M1_BB_AUDIO, 8196)?,
        &mut defect,
        &mut protocol,
    );
    record(
        score_masked(&replay_depth, &cpu_depth, &M1_DP_NOMINAL, 122_880)?,
        &mut defect,
        &mut protocol,
    );
    record(
        score_masked(&head_depth, &cpu_depth, &M1_DP_HEAD, 122_880)?,
        &mut defect,
        &mut protocol,
    );
    for (step, expected) in backbone_expected.iter().enumerate() {
        let row = score_row(&replay_backbone, step, super::BB_VOCAB)?;
        note_id(
            "backbone_scores",
            &format!("step={step}"),
            row,
            *expected,
            &mut defect,
        )?;
    }
    for (index, id) in depth_expected {
        let frame = index / super::HEAD_N;
        let step = index % super::HEAD_N;
        let row = score_row(&replay_depth, index, depth_vocab)?;
        note_id(
            "depth_scores",
            &format!("frame={frame} step={step}"),
            row,
            id,
            &mut defect,
        )?;
    }
    let (device_backbone, device_depth) =
        model.greedy_ids(&projected, &hidden, M1_TEXT, fed, &frames)?;
    println!(
        "GRAPH ids_replay captures={} launches={}",
        model.graph_captures(),
        model.graph_launches()
    );
    ensure!(
        model.graph_captures() == 0 && model.graph_launches() == graph_replay_launches,
        "ids replay"
    );
    match_argmax(
        &raw_backbone,
        &device_backbone,
        super::BB_VOCAB,
        "backbone",
        &mut defect,
    )?;
    match_argmax(&raw_depth, &device_depth, depth_vocab, "depth", &mut defect)?;
    const PROD_TEXT: usize = 203;
    const PROD_DEPTH: usize = 64;
    const PROD_AUDIO: usize = 63;
    ensure!(PROD_DEPTH == super::DP_FRAMES, "production depth");
    ensure!(PROD_TEXT + PROD_AUDIO <= super::BB_MAX, "production length");
    let prod_first_launches = u64::try_from(PROD_DEPTH + PROD_AUDIO)?;
    let prod_replay_launches = u64::try_from(1 + PROD_DEPTH + PROD_AUDIO)?;
    let prod_frames = prod_codes(PROD_DEPTH);
    let prod_fed = &prod_frames[..PROD_AUDIO * super::BOOKS];
    let prod_projected = prod_f32(PROD_TEXT * super::BB_H);
    let prod_cond = prod_f32(PROD_DEPTH * super::BB_H);
    let (prod_backbone, prod_depth) = model.greedy_decode(
        &prod_projected,
        &prod_cond,
        PROD_TEXT,
        prod_fed,
        &prod_frames,
        false,
    )?;
    println!(
        "GRAPH production_capture captures={} launches={}",
        model.graph_captures(),
        model.graph_launches()
    );
    ensure!(
        model.graph_captures() == 1 && model.graph_launches() == prod_first_launches,
        "production capture"
    );
    let (prod_backbone_ids, prod_depth_ids) = model.greedy_ids(
        &prod_projected,
        &prod_cond,
        PROD_TEXT,
        prod_fed,
        &prod_frames,
    )?;
    println!(
        "GRAPH production_replay captures={} launches={}",
        model.graph_captures(),
        model.graph_launches()
    );
    ensure!(
        model.graph_captures() == 0 && model.graph_launches() == prod_replay_launches,
        "production replay"
    );
    match_argmax(
        &prod_backbone,
        &prod_backbone_ids,
        super::BB_VOCAB,
        "production_backbone",
        &mut defect,
    )?;
    match_argmax(
        &prod_depth,
        &prod_depth_ids,
        depth_vocab,
        "production_depth",
        &mut defect,
    )?;
    println!("FREE_RUN role=measurement near_tie={NEAR_TIE}");
    let _ = std::io::Write::flush(&mut std::io::stdout());
    finish_gate(defect, protocol)
}
