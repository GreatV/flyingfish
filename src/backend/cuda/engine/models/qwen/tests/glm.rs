use super::super::*;
use crate::backend::cuda::engine::mixer_state::StateStore;
use crate::backend::cuda::engine::models::mtp::GlmMtpRuntime;
use crate::backend::cuda::engine::models::mtp::GlmMtpShared;
use crate::backend::cuda::engine::models::mtp::glm_mtp_draft_step_config;
use crate::generate::mtp::MtpHiddenTap;
use crate::generate::mtp::MtpOptions;
use crate::generate::mtp::MtpRecurrentTap;
use sha2::{Digest, Sha256};
use std::io::{BufReader, BufWriter, Read, Write};

struct Reference {
    record: serde_json::Value,
    tokens: Vec<u32>,
    limit: f64,
}

impl Reference {
    fn load(root: &Path) -> Result<Self> {
        let record: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("composition.json"))?)?;
        let token_bytes = std::fs::read(root.join("tokens.json"))?;
        let expected_round = match std::env::var_os("G1_COMPOSITION_ROUND") {
            Some(value) => value
                .into_string()
                .map_err(|_| anyhow::anyhow!("G1_COMPOSITION_ROUND is not UTF-8"))?,
            None => "r2".to_owned(),
        };
        ensure!(
            expected_round == "r2" || expected_round == "s2",
            "G1_COMPOSITION_ROUND must be r2 or s2"
        );
        let tokens_sha = format!("{:x}", Sha256::digest(&token_bytes));
        let expected_token_sha = if expected_round == "r2" {
            "9c5eb391cc756e43aee6bd95b0877f7f32e0f78c6afeb72dac7b9eb285f231c7".to_owned()
        } else {
            let value = std::env::var("G1_COMPOSITION_SEQUENCE_SHA256")
                .context("s2 requires G1_COMPOSITION_SEQUENCE_SHA256")?;
            ensure!(
                value.len() == 64
                    && value
                        .chars()
                        .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
                "G1_COMPOSITION_SEQUENCE_SHA256 must be 64 lowercase hex digits"
            );
            value
        };
        ensure!(
            format!("{:x}", Sha256::digest(&token_bytes)) == expected_token_sha,
            "Runner FAIL frozen token integrity"
        );
        let tokens: serde_json::Value = serde_json::from_slice(&token_bytes)?;
        let tokens: Vec<u32> = serde_json::from_value(tokens["input_ids"].clone())?;
        let floor = record["publisher_path_floor"]["largest_pair_mean_position_max_abs"]
            .as_f64()
            .context("missing publisher path floor")?;
        if expected_round == "s2" {
            let domain = std::env::var("G1_COMPOSITION_SEQUENCE_DOMAIN")
                .context("s2 requires G1_COMPOSITION_SEQUENCE_DOMAIN")?;
            ensure!(
                domain == "source_code_math" && record["sequence_domain"] == "source_code_math",
                "Runner FAIL s2 sequence domain"
            );
        }
        ensure!(
            record["round"] == expected_round
                && record["frozen"] == true
                && record["candidate_run"] == false
                && record["publisher_only"] == true
                && record["model_definition"] == "50e35cc0ca18ec19b80653690de553e6decf74f5"
                && record["native_backend"] == "0e5764aa5c27d0f005117a92645156481540950a"
                && record["tokens"]["source_sha256"] == tokens_sha
                && record["tokens"]["count"] == 600
                && record["tokens"]["teacher_forced_logits"] == 599
                && record["tokens"]["added_bos"] == false
                && record["repeat_identity"]["different_fp32_bits"] == 0
                && tokens.len() == 600
                && tokens.iter().all(|&id| id < 154880)
                && floor.is_finite()
                && floor > 0.0,
            "Runner FAIL frozen GLM composition contract"
        );
        let loads = record["clean_load_summary"]
            .as_array()
            .context("clean loads missing")?;
        ensure!(
            loads.len() == 45
                && loads.iter().enumerate().all(|(i, load)| {
                    load["layer"] == i
                        && load["missing"] == 0
                        && load["unexpected"] == 0
                        && load["newly_initialized"] == 0
                }),
            "Runner FAIL publisher clean-load report"
        );
        let positions = record["positions"]
            .as_array()
            .context("reference rows missing")?;
        ensure!(positions.len() == 599, "Runner FAIL reference row count");
        for (i, row) in positions.iter().enumerate() {
            ensure!(
                row["position"] == i && row["target_id"] == tokens[i + 1],
                "Runner FAIL frozen token alignment at {i}"
            );
            ensure!(
                row["max_publisher_logit_spread"]
                    .as_f64()
                    .is_some_and(|v| v.is_finite() && v >= 0.0),
                "Runner FAIL reference spread at {i}"
            );
            for arm in ["R1", "R2", "R3", "R4", "R5"] {
                ensure!(
                    row[format!("{arm}_id")]
                        .as_u64()
                        .is_some_and(|v| v < 154880)
                        && row[format!("{arm}_margin")]
                            .as_f64()
                            .is_some_and(|v| v.is_finite() && v >= 0.0),
                    "Runner FAIL reference ID/margin {arm} at {i}"
                );
            }
        }
        for arm in ["R1", "R2", "R3", "R4", "R5"] {
            let schedule: Vec<usize> = serde_json::from_value(record["arms"][arm].clone())?;
            ensure!(
                schedule.iter().all(|&v| v > 0)
                    && schedule.iter().sum::<usize>() == 599
                    && record["arms"][arm] == record["head_schedules"][arm]
                    && record["arm_nll"][arm].as_f64().is_some_and(f64::is_finite),
                "Runner FAIL reference arm/head schedule {arm}"
            );
            if matches!(arm, "R1" | "R2") {
                ensure!(schedule == vec![1; 599], "Runner FAIL singleton arm {arm}");
            }
        }
        let mut means = [0.0; 5];
        for (arm, mean) in ["R1", "R2", "R3", "R4", "R5"].into_iter().zip(&mut means) {
            let file = std::fs::File::open(root.join(format!("{arm}-logits.fp32")))?;
            ensure!(
                file.metadata()?.len() == 599 * 154880 * 4,
                "Runner FAIL reference extent {arm}"
            );
            let mut reader = BufReader::new(file);
            for &target in &tokens[1..] {
                *mean += nll(&read_logits(&mut reader, 154880)?, target as usize)?;
            }
            *mean /= 599.0;
        }
        let limit = nll_limit(&means)?;
        if expected_round == "r2" {
            ensure!(
                (limit - 0.04456232760365619).abs() < 1e-12,
                "Runner FAIL frozen reference NLL limit {limit:.17}"
            );
        } else {
            ensure!(
                (limit - 0.01461872453804158).abs() < 1e-12,
                "Runner FAIL frozen s2 reference NLL limit {limit:.17}"
            );
            let recorded = record["reference_nll_limit"]
                .as_f64()
                .context("s2 reference_nll_limit missing")?;
            ensure!(
                recorded.is_finite() && recorded > 0.0 && (limit - recorded).abs() <= 1.0e-5,
                "Runner FAIL s2 reference NLL limit limit={limit:.17} recorded={recorded:.17}"
            );
        }
        println!(
            "G1_REFERENCE_NLL round={expected_round} means={means:?} limit={limit:.17} logit_spread_diagnostic={floor:.17}"
        );
        Ok(Self {
            record,
            tokens,
            limit,
        })
    }
}

fn read_logits(reader: &mut impl Read, width: usize) -> Result<Vec<f32>> {
    let mut bytes = vec![0; width * 4];
    reader.read_exact(&mut bytes)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| f32::from_le_bytes(*v))
        .collect())
}

fn nll_limit(means: &[f64; 5]) -> Result<f64> {
    ensure!(
        means.iter().all(|v| v.is_finite()),
        "Runner FAIL reference NLL non-finite"
    );
    let low = means.iter().copied().fold(f64::INFINITY, f64::min);
    let high = means.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    ensure!(high > low, "Runner FAIL reference NLL floor absent");
    Ok(2.0 * (high - low))
}

fn nll(logits: &[f32], target: usize) -> Result<f64> {
    ensure!(
        target < logits.len() && logits.iter().all(|v| v.is_finite()),
        "Runner FAIL composition logit extent/non-finite value"
    );
    let max = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    Ok(max
        + logits
            .iter()
            .map(|&v| (f64::from(v) - max).exp())
            .sum::<f64>()
            .ln()
        - f64::from(logits[target]))
}

fn id_defect(id: usize, expected: usize, margin: f64, spread: f64) -> bool {
    margin > spread && id != expected
}

struct Score<'a> {
    reference: &'a Reference,
    readers: Vec<BufReader<std::fs::File>>,
    output: BufWriter<std::fs::File>,
    total_nll: f64,
    reference_nll: [f64; 5],
    defects: usize,
    exempt: usize,
    control: usize,
    first_id: Option<usize>,
    first_required_id: Option<usize>,
    first_logit: Option<usize>,
    rows: usize,
}

impl<'a> Score<'a> {
    fn new(root: &Path, output: &Path, reference: &'a Reference) -> Result<Self> {
        let readers = ["R1", "R2", "R3", "R4", "R5"]
            .into_iter()
            .map(|arm| {
                let file = std::fs::File::open(root.join(format!("{arm}-logits.fp32")))?;
                ensure!(
                    file.metadata()?.len() == 599 * 154880 * 4,
                    "Runner FAIL reference logits extent {arm}"
                );
                Ok(BufReader::new(file))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            reference,
            readers,
            output: BufWriter::new(std::fs::File::create_new(output)?),
            total_nll: 0.0,
            reference_nll: [0.0; 5],
            defects: 0,
            exempt: 0,
            control: 0,
            first_id: None,
            first_required_id: None,
            first_logit: None,
            rows: 0,
        })
    }

    fn row(&mut self, position: usize, logits: &[f32]) -> Result<()> {
        ensure!(
            position == self.rows && logits.len() == 154880,
            "Runner FAIL candidate row alignment"
        );
        let target = self.reference.tokens[position + 1] as usize;
        let loss = nll(logits, target)?;
        self.total_nll += loss;
        for value in logits {
            self.output.write_all(&value.to_le_bytes())?;
        }
        let mut order: Vec<_> = (0..logits.len()).collect();
        order.select_nth_unstable_by(1, |&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        let id = order[0];
        let margin = f64::from(logits[id]) - f64::from(logits[order[1]]);
        let row = &self.reference.record["positions"][position];
        let expected = row["R1_id"].as_u64().context("R1 ID missing")? as usize;
        let reference_margin = row["R1_margin"].as_f64().context("R1 margin missing")?;
        let spread = row["max_publisher_logit_spread"]
            .as_f64()
            .context("spread missing")?;
        let required = reference_margin > spread;
        let defect = id_defect(id, expected, reference_margin, spread);
        self.defects += usize::from(defect);
        self.exempt += usize::from(!required);
        self.control += usize::from(id_defect(
            (expected + 1) % logits.len(),
            expected,
            reference_margin,
            spread,
        ));
        if id != expected {
            self.first_id.get_or_insert(position);
        }
        if defect {
            self.first_required_id.get_or_insert(position);
        }
        let mut distances = Vec::new();
        let mut reference_losses = Vec::new();
        for (arm, reader) in self.readers.iter_mut().enumerate() {
            let values = read_logits(reader, logits.len())?;
            let reference_loss = nll(&values, target)?;
            self.reference_nll[arm] += reference_loss;
            reference_losses.push(reference_loss);
            let mut max = 0.0f64;
            let mut squares = 0.0;
            for (&got, &want) in logits.iter().zip(&values) {
                let delta = (f64::from(got) - f64::from(want)).abs();
                max = max.max(delta);
                squares += delta * delta;
            }
            distances.push((max, (squares / logits.len() as f64).sqrt()));
        }
        if distances[0].0 > spread {
            self.first_logit.get_or_insert(position);
        }
        println!(
            "G1_COMPOSITION_ROW position={position} id={id} margin={margin:.12e} nll={loss:.12e} required={required} defect={defect} reference={row} reference_nll={reference_losses:?} distances_max_rms={distances:?}"
        );
        self.rows += 1;
        Ok(())
    }

    fn finish(&mut self, informational: bool) -> Result<bool> {
        self.output.flush()?;
        ensure!(
            self.rows == 599 && self.control > 0,
            "Runner FAIL composition extent/control"
        );
        let reference = self.reference_nll[0] / self.rows as f64;
        let delta = self.total_nll / self.rows as f64 - reference;
        let pass = delta.abs() <= self.reference.limit && self.defects == 0;
        println!(
            "{} G1_COMPOSITION informational={informational} rows={} mean_nll={:.12e} reference_nll={reference:.12e} delta={delta:.12e} limit={:.12e} id_defects={} margin_exempt={} first_id={:?} first_required_id={:?} first_logit_diagnostic={:?} vocabulary_rotation_control={}",
            if informational {
                "DIAGNOSTIC"
            } else if pass {
                "PASS"
            } else {
                "DEFECT"
            },
            self.rows,
            self.total_nll / self.rows as f64,
            self.reference.limit,
            self.defects,
            self.exempt,
            self.first_id,
            self.first_required_id,
            self.first_logit,
            self.control
        );
        Ok(pass)
    }
}

fn check_counts(calls: &[[usize; 10]], end: usize) -> Result<()> {
    ensure!(
        calls.len() == 45 && calls.iter().all(|v| v[..9] == [end; 9]),
        "DEFECT skipped or repeated GLM layer stage"
    );
    Ok(())
}

fn live_state(engine: &Engine, end: usize) -> Result<()> {
    let q = engine.qwen.as_ref().context("GLM runtime absent")?;
    let calls = q
        .glm_calls
        .as_ref()
        .context("GLM execution counts absent")?
        .borrow();
    check_counts(&calls, end)?;
    ensure!(
        engine.state.gdn.len() == 34
            && engine.state.dsa.len() == 11
            && q.layers.iter().filter(|v| v.native.is_some()).count() == 42
            && engine.hc.is_some()
            && engine.moe_slots.is_some(),
        "DEFECT GLM live binding counts"
    );
    let stream = &engine.device.stream;
    let sequence = stream.clone_dtoh(
        engine
            .state
            .sequence
            .as_ref()
            .context("GLM sequence absent")?,
    )?;
    let scheduled_end = end + usize::from(engine.position == end);
    ensure!(
        sequence[2] == scheduled_end as i32 && sequence[0] + sequence[1] == sequence[2],
        "DEFECT GLM scheduled sequence end={end} meta={sequence:?}"
    );
    for (layer, state) in engine.state.dsa.iter().enumerate() {
        let meta = stream.clone_dtoh(&state.meta)?;
        let ids = stream.clone_dtoh(&state.token_ids.slice(..end))?;
        ensure!(
            meta[..4] == sequence[..4]
                && meta[4] == 0
                && ids.iter().enumerate().all(|(i, &v)| v == i as i32),
            "DEFECT stale DSA state layer={layer} end={end} meta={meta:?}"
        );
    }
    println!(
        "G1_COMPOSITION_LIVE end={end} layers=45 stages_per_layer=9 KDA=34 DSA=11 native_expert_layers=42 head_calls={}",
        calls[0][9]
    );
    Ok(())
}

#[test]
fn composition_controls_reject_label_shift_and_skipped_layer() -> Result<()> {
    let limit = nll_limit(&[1.0, 1.0, 1.01, 1.02, 1.015])?;
    assert!((limit - 0.04).abs() < 1e-12);
    assert!(0.05 > limit && 0.05 < 2.0 * 1.2718517780303955);
    check_reset_meta(&[0, 1, 1, 37, 0, 0, 0, 0], 37)?;
    assert!(check_reset_meta(&[0, 0, 0, 37, 0, 0, 0, 0], 37).is_err());
    let logits = [2.0, 1.0, -1.0];
    assert!(nll(&[-1.0, 2.0, 1.0], 0)? - nll(&logits, 0)? > 2.0);
    assert!((nll(&[102.0, 101.0, 99.0], 0)? - nll(&logits, 0)?).abs() < 1e-12);
    assert!(id_defect(1, 0, 1.0, 0.5));
    assert!(!id_defect(1, 0, 1.0, 1.0));
    let mut calls = vec![[7; 10]; 45];
    check_counts(&calls, 7)?;
    calls[17][3] -= 1;
    assert!(check_counts(&calls, 7).is_err());
    calls[17][3] += 2;
    assert!(check_counts(&calls, 7).is_err());
    Ok(())
}

fn check_reset_meta(meta: &[i32], capacity: u32) -> Result<()> {
    // Metadata describes the scheduled first token, with no completed prefix.
    ensure!(
        meta == [0, 1, 1, capacity as i32, 0, 0, 0, 0],
        "DEFECT stale DSA reset meta={meta:?}"
    );
    Ok(())
}

fn reject_control(name: &str, values: &[f32], expected: &[f32]) -> Result<()> {
    ensure!(
        values.len() == expected.len() && values.iter().all(|v| v.is_finite()),
        "Runner FAIL control {name} extent/non-finite logits"
    );
    let different = values
        .iter()
        .zip(expected)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    ensure!(different > 0, "Runner FAIL undetected control {name}");
    println!("PASS G1_COMPOSITION_CONTROL name={name} different_logit_bits={different}");
    Ok(())
}

fn composition_controls(
    engine: &mut Engine,
    tokens: &[u32],
    first: &[f32],
    second: &[f32],
) -> Result<()> {
    engine.reset()?;
    engine.prefill(&tokens[1..2], None)?;
    reject_control("token_shift", &engine.decode_logits()?, first)?;
    engine.reset()?;
    engine.qwen.as_mut().context("GLM runtime absent")?.layers[3]
        .native
        .as_mut()
        .context("GLM layer3 native experts absent")?
        .wrong_route = true;
    let result = engine.prefill(&tokens[..1], None);
    engine.qwen.as_mut().context("GLM runtime absent")?.layers[3]
        .native
        .as_mut()
        .context("GLM layer3 native experts absent")?
        .wrong_route = false;
    result?;
    reject_control("wrong_selected_expert", &engine.decode_logits()?, first)?;
    for kda in [true, false] {
        engine.reset()?;
        engine.prefill(&tokens[..1], None)?;
        let stream = &engine.device.stream;
        if kda {
            for state in &mut engine.state.gdn {
                stream.memset_zeros(&mut state.s)?;
                stream.memset_zeros(&mut state.history)?;
            }
        } else {
            for state in &mut engine.state.dsa {
                stream.memcpy_htod(&[-1i32], &mut state.token_ids.slice_mut(..1))?;
            }
        }
        engine.set_token(tokens[1])?;
        engine.decode(false, None)?;
        reject_control(
            if kda { "stale_KDA" } else { "stale_DSA" },
            &engine.decode_logits()?,
            second,
        )?;
    }
    engine.reset()?;
    Ok(())
}

fn composition_settings() -> Result<crate::backend::Settings> {
    Ok(crate::backend::Settings {
        tree_builder: crate::backend::TreeBuilder::Waves,
        spec_budget: crate::backend::SpecBudget::Chain,
        spec_graph: false,
        draft_model: None,
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::generate::kv::KvFormat::Bf16,
        runtime_dir: Some(PathBuf::from(
            std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("runtime missing")?,
        )),
    })
}

/// The checks every composition gate makes of its loaded engine.
fn composition_engine_checks(engine: &Engine) -> Result<()> {
    ensure!(
        engine.workspace_rows
            == engine
                .qwen
                .as_ref()
                .context("GLM runtime missing")?
                .workspace_rows as usize,
        "Runner FAIL allocated GLM projection row pitch changed during slot admission"
    );
    ensure!(
        engine.model_spec.architecture == crate::model_spec::Architecture::Glm5Next
            && engine.config.vocab_size == 154880
            && engine.config.num_hidden_layers == 45,
        "Runner FAIL GLM geometry"
    );
    Ok(())
}

fn load_composition_engine() -> Result<Engine> {
    crate::test_support::gpu_window("GPU window required")?;
    let model = PathBuf::from(std::env::var_os("FF_GLM_MODEL").context("GLM model missing")?);
    let settings = composition_settings()?;
    #[cfg(feature = "rocm")]
    Engine::calibrate(&model, 0, 640, None, settings.clone())?;
    if let Some(waves) = std::env::var_os("FF_GLM_FORCED_WAVES") {
        crate::experts::plan::FORCED_WAVES.set(Some(
            waves
                .to_str()
                .context("FF_GLM_FORCED_WAVES is not text")?
                .parse()?,
        ));
    }
    let loaded = Engine::load(&model, 0, 640, None, settings);
    crate::experts::plan::FORCED_WAVES.set(None);
    let engine = loaded?;
    composition_engine_checks(&engine)?;
    Ok(engine)
}

/// The engine of the MTP gates, loaded as `load_mtp_inner` loads it: the setup mode that reserves the MTP
/// attachment at load (an attachment after a load in the mode `Ready` finds only what that load left), the
/// attachment bound for the resident engine, the graphs captured when the options name them, then the
/// closure made Ready.
#[cfg(feature = "cuda")]
fn load_composition_mtp_engine(options: MtpOptions) -> Result<Engine> {
    crate::test_support::gpu_window("GPU window required")?;
    let model = PathBuf::from(std::env::var_os("FF_GLM_MODEL").context("GLM model missing")?);
    let started = std::time::Instant::now();
    let mut engine = Engine::load_kind_for(
        &model,
        0,
        640,
        None,
        composition_settings()?,
        crate::backend::cuda::engine::SetupMode::Mtp {
            verify_rows: options.verify_rows(None)?,
        },
    )?;
    engine.mtp_enable_resident(options)?;
    if options.graph {
        engine.capture()?;
    }
    engine.closure.ready(started)?;
    composition_engine_checks(&engine)?;
    Ok(engine)
}

#[test]
#[ignore = "official GLM model, frozen r2 composition reference and exclusive GPU lease"]
fn glm_composition_gpu() -> Result<()> {
    let root =
        PathBuf::from(std::env::var_os("G1_COMPOSITION_REFERENCE").context("reference missing")?);
    let reference = Reference::load(&root)?;
    let output =
        PathBuf::from(std::env::var_os("G1_COMPOSITION_OUTPUT").context("output missing")?);
    std::fs::create_dir(&output)?;
    let mut engine = load_composition_engine()?;
    let mut score = Score::new(&root, &output.join("decode.fp32"), &reference)?;
    engine.prefill(&reference.tokens[..1], None)?;
    live_state(&engine, 1)?;
    let first = engine.decode_logits()?;
    score.row(0, &first)?;
    let mut second = None;
    for position in 1..599 {
        engine.set_token(reference.tokens[position])?;
        {
            #[cfg(feature = "cuda")]
            let _range = crate::backend::cuda::profile::Range::new(
                matches!(
                    position,
                    1 | 3
                        | 4
                        | 5
                        | 7
                        | 8
                        | 9
                        | 31
                        | 32
                        | 33
                        | 127
                        | 128
                        | 129
                        | 511
                        | 512
                        | 513
                        | 598
                ),
                c"glm_eager_decode",
            );
            engine.decode(false, None)?;
        }
        live_state(&engine, position + 1)?;
        let logits = engine.decode_logits()?;
        score.row(position, &logits)?;
        if position == 1 {
            second = Some(logits);
        }
    }
    let accepted = score.finish(false)?;
    drop(score);
    engine.reset()?;
    let stream = &engine.device.stream;
    for state in &engine.state.gdn {
        ensure!(
            stream.clone_dtoh(&state.s)?.iter().all(|&v| v == 0.0)
                && stream.clone_dtoh(&state.history)?.iter().all(|&v| v == 0.0),
            "DEFECT stale KDA reset"
        );
    }
    for state in &engine.state.dsa {
        check_reset_meta(&stream.clone_dtoh(&state.meta)?, engine.capacity as u32)?;
    }
    engine.prefill(&reference.tokens[..1], None)?;
    ensure!(
        engine
            .decode_logits()?
            .iter()
            .zip(&first)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "DEFECT reset first-token logit identity"
    );
    println!("PASS G1_COMPOSITION_RESET KDA=34 DSA=11 first_token_bits=0");
    composition_controls(
        &mut engine,
        &reference.tokens,
        &first,
        &second.context("second candidate row missing")?,
    )?;
    composition_chunks(&mut engine, &root, &output, &reference)?;
    ensure!(accepted, "DEFECT GLM production composition");
    Ok(())
}

fn composition_chunks(
    engine: &mut Engine,
    root: &Path,
    output: &Path,
    reference: &Reference,
) -> Result<()> {
    engine.reset()?;
    let mut chunks = Score::new(root, &output.join("chunked.fp32"), reference)?;
    engine.prefill_chunks(&reference.tokens[..599], None, 599, |e, ids| {
        live_state(e, e.position + ids.len())?;
        for row in 0..ids.len() {
            e.state.set_sequence(
                &e.device.stream,
                e.position as u32,
                (row + 1) as u32,
                e.workspace_rows as u32,
            )?;
            e.qwen_operator(
                crate::backend::Operator::Head,
                0,
                crate::backend::Step {
                    rows: row + 1,
                    input: crate::backend::Input::Ids,
                    head: Head::Last,
                    mask: crate::backend::Mask::Causal,
                },
                &mut None,
            )?;
            e.logits_cache.mark_valid();
            chunks.row(e.position + row, &e.decode_logits()?)?;
        }
        Ok(())
    })?;
    chunks.finish(true)?;
    Ok(())
}

fn graph_native_state(engine: &Engine, full: bool) -> Result<Vec<u8>> {
    let stream = &engine.device.stream;
    let mut bytes = Vec::new();
    macro_rules! floats {
        ($items:expr) => {
            for value in $items {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        };
    }
    macro_rules! integers {
        ($items:expr) => {
            for value in $items {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        };
    }
    for state in &engine.state.gdn {
        floats!(stream.clone_dtoh(&state.s)?);
        floats!(stream.clone_dtoh(&state.history)?);
    }
    for state in &engine.state.dsa {
        for buffer in [&state.latent, &state.packed, &state.pool_keys] {
            integers!(stream.clone_dtoh(buffer)?.into_iter().map(bf16::to_bits));
        }
        for buffer in [&state.token_ids, &state.pool_ids, &state.meta] {
            integers!(stream.clone_dtoh(buffer)?);
        }
    }
    if let Some(mtp_state) = &engine.mtp_state {
        for state in &mtp_state.dsa {
            for buffer in [&state.latent, &state.packed, &state.pool_keys] {
                integers!(stream.clone_dtoh(buffer)?.into_iter().map(bf16::to_bits));
            }
            for buffer in [&state.token_ids, &state.pool_ids, &state.meta] {
                integers!(stream.clone_dtoh(buffer)?);
            }
        }
    }
    integers!(
        stream.clone_dtoh(
            engine
                .state
                .sequence
                .as_ref()
                .context("sequence metadata missing")?
        )?
    );
    for native in engine
        .qwen
        .as_ref()
        .context("runtime missing")?
        .layers
        .iter()
        .filter_map(|layer| layer.native.as_ref())
    {
        let (ids, weights) = native.plans[0].read_route(stream)?;
        integers!(ids.iter().copied());
        floats!(weights);
        let valid = stream.clone_dtoh(&native.valid)?;
        if full {
            integers!(valid);
        } else {
            let pointers = stream.clone_dtoh(&native.pointers)?;
            let slots = engine.moe_slots.as_ref().context("tier service missing")?;
            if slots.can_native_dispatch(native.slot_layer) {
                let (live_pointers, live_valid) = slots.native_dispatch(native.slot_layer)?;
                for id in ids {
                    let expert = usize::try_from(id).context("negative selected expert")?;
                    ensure!(
                        valid[expert] == 1
                            && live_valid[expert] == 1
                            && pointers[expert * 6..(expert + 1) * 6]
                                == live_pointers[expert * 6..(expert + 1) * 6],
                        "DEFECT stale native expert dispatch layer={} expert={expert}",
                        native.slot_layer
                    );
                    integers!([valid[expert]]);
                }
            } else {
                for id in ids {
                    let expert = usize::try_from(id).context("negative selected expert")?;
                    ensure!(
                        valid[expert] == 1,
                        "DEFECT unrouted native expert dispatch layer={} expert={expert}",
                        native.slot_layer
                    );
                    integers!([valid[expert]]);
                }
            }
        }
    }
    Ok(bytes)
}

#[cfg(feature = "cuda")]
#[derive(Clone)]
struct DsaStateSnapshot {
    buffers: [Vec<bf16>; 3],
    indices: [Vec<i32>; 3],
}

#[cfg(feature = "cuda")]
#[derive(Clone)]
struct GraphStepCheckpoint {
    gdn: Vec<[Vec<f32>; 2]>,
    dsa: Vec<DsaStateSnapshot>,
    sequence: Vec<i32>,
    work_position: Vec<i32>,
    work_length: Vec<i32>,
    work_token: Vec<u32>,
    work_x: Vec<bf16>,
    work_n: Vec<bf16>,
    token: u32,
    position: usize,
    pending_token: Option<u32>,
    resident_ids_len: usize,
    last_input: Option<PrefixLastInputKind>,
    logits: PrefixLogitsCache,
    committed_prefix_ids: Vec<u32>,
}

#[cfg(feature = "cuda")]
impl GraphStepCheckpoint {
    fn save(engine: &Engine) -> Result<Self> {
        let s = &engine.device.stream;
        Ok(Self {
            gdn: engine
                .state
                .gdn
                .iter()
                .map(|state| Ok([s.clone_dtoh(&state.s)?, s.clone_dtoh(&state.history)?]))
                .collect::<Result<_>>()?,
            dsa: engine
                .state
                .dsa
                .iter()
                .map(|state| {
                    Ok(DsaStateSnapshot {
                        buffers: [
                            s.clone_dtoh(&state.latent)?,
                            s.clone_dtoh(&state.packed)?,
                            s.clone_dtoh(&state.pool_keys)?,
                        ],
                        indices: [
                            s.clone_dtoh(&state.token_ids)?,
                            s.clone_dtoh(&state.pool_ids)?,
                            s.clone_dtoh(&state.meta)?,
                        ],
                    })
                })
                .collect::<Result<_>>()?,
            sequence: s.clone_dtoh(engine.state.sequence.as_ref().context("sequence missing")?)?,
            work_position: s.clone_dtoh(&engine.work.position)?,
            work_length: s.clone_dtoh(&engine.work.length)?,
            work_token: s.clone_dtoh(&engine.work.token)?,
            work_x: s.clone_dtoh(&engine.work.x)?,
            work_n: s.clone_dtoh(&engine.work.n)?,
            token: engine.token()?,
            position: engine.position,
            pending_token: engine.pending_token,
            resident_ids_len: engine.resident_ids_len,
            last_input: engine.last_input_kind,
            logits: engine.logits_cache,
            committed_prefix_ids: engine.committed_prefix_ids.clone(),
        })
    }

    fn restore(&self, engine: &mut Engine) -> Result<()> {
        let s = &engine.device.stream;
        for (source, target) in self.gdn.iter().zip(&mut engine.state.gdn) {
            s.memcpy_htod(&source[0], &mut target.s)?;
            s.memcpy_htod(&source[1], &mut target.history)?;
        }
        for (source, target) in self.dsa.iter().zip(&mut engine.state.dsa) {
            s.memcpy_htod(&source.buffers[0], &mut target.latent)?;
            s.memcpy_htod(&source.buffers[1], &mut target.packed)?;
            s.memcpy_htod(&source.buffers[2], &mut target.pool_keys)?;
            s.memcpy_htod(&source.indices[0], &mut target.token_ids)?;
            s.memcpy_htod(&source.indices[1], &mut target.pool_ids)?;
            s.memcpy_htod(&source.indices[2], &mut target.meta)?;
        }
        s.memcpy_htod(
            &self.sequence,
            engine.state.sequence.as_mut().context("sequence missing")?,
        )?;
        s.memcpy_htod(&self.work_position, &mut engine.work.position)?;
        s.memcpy_htod(&self.work_length, &mut engine.work.length)?;
        s.memcpy_htod(&self.work_token, &mut engine.work.token)?;
        s.memcpy_htod(&self.work_x, &mut engine.work.x)?;
        s.memcpy_htod(&self.work_n, &mut engine.work.n)?;
        engine.position = self.position;
        engine.set_token(self.token)?;
        engine.pending_token = self.pending_token;
        engine.resident_ids_len = self.resident_ids_len;
        engine.last_input_kind = self.last_input;
        engine.logits_cache = self.logits;
        engine.committed_prefix_ids = self.committed_prefix_ids.clone();
        Ok(())
    }
}

fn graph_counts(engine: &Engine) -> Result<()> {
    use cudarc::driver::sys::CUgraphNodeType;
    ensure!(engine.glm_graph_count() == 84, "GLM graph segment count");
    let mut total = [0usize; 3];
    for (layer, native) in engine
        .qwen
        .as_ref()
        .context("runtime missing")?
        .layers
        .iter()
        .enumerate()
        .filter_map(|(i, layer)| layer.native.as_ref().map(|native| (i, native)))
    {
        let pair = native.graphs.as_ref().context("graphs missing")?;
        for (part, graph) in [("prefix", &pair.0), ("suffix", &pair.1)] {
            let mut count = 0;
            unsafe {
                sys::cuGraphGetNodes(graph.cu_graph(), std::ptr::null_mut(), &mut count)
                    .result()?;
            }
            let mut nodes = vec![std::ptr::null_mut(); count];
            unsafe {
                sys::cuGraphGetNodes(graph.cu_graph(), nodes.as_mut_ptr(), &mut count).result()?;
            }
            let mut kinds = [0usize; 3];
            for node in nodes.into_iter().take(count) {
                let mut kind = CUgraphNodeType::CU_GRAPH_NODE_TYPE_EMPTY;
                unsafe {
                    sys::cuGraphNodeGetType(node, &mut kind).result()?;
                }
                kinds[match kind {
                    CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL => 0,
                    CUgraphNodeType::CU_GRAPH_NODE_TYPE_MEMCPY => 1,
                    _ => 2,
                }] += 1;
            }
            println!(
                "GLM_GRAPH_NODES layer={layer} part={part} kernel={} copy={} other={}",
                kinds[0], kinds[1], kinds[2]
            );
            for (sum, count) in total.iter_mut().zip(kinds) {
                *sum += count;
            }
        }
    }
    println!(
        "GLM_GRAPH_NODES_TOTAL kernel={} copy={} other={} submissions=84 route_d2h_bytes=2688 dispatch_h2d_bytes=628992",
        total[0], total[1], total[2]
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "official GLM model graph capture and rollback controls"]
fn glm_graph_capture_gpu() -> Result<()> {
    let mut engine = load_composition_engine()?;
    ensure!(engine.graph_decode(), "GLM graph capability missing");
    graph_counts(&engine)?;
    let graphs: Vec<_> = engine
        .qwen
        .as_mut()
        .context("runtime missing")?
        .layers
        .iter_mut()
        .filter_map(|layer| layer.native.as_mut())
        .map(|native| native.graphs.take())
        .collect();
    let ready = engine.closure.clone();
    for stage in [
        Some(CaptureFault::Begin),
        Some(CaptureFault::End),
        Some(CaptureFault::Instantiate),
        None,
    ] {
        engine.closure = Rc::new(crate::backend::cuda::calibrate::closure::Closure::new(
            false,
            "GLM capture fault gate".into(),
        ));
        engine.closure.freeze_fixed()?;
        engine.capture_fail_stage = stage;
        engine.capture_fail_after_layer = if stage.is_none() { Some((4, 1)) } else { None };
        let before = graph_native_state(&engine, true)?;
        let result = engine.capture_glm();
        ensure!(
            result.is_err() && engine.poisoned && engine.glm_graph_count() == 0,
            "DEFECT capture fault did not poison/dispose"
        );
        ensure!(
            graph_native_state(&engine, true)? == before,
            "DEFECT capture fault changed native state"
        );
        ensure!(
            engine.advance(false, None).is_err(),
            "DEFECT capture fault permitted decode"
        );
        println!(
            "GLM_CAPTURE_CONTROL stage={stage:?} state_bits=0 unpublished=true poisoned=true PASS"
        );
        engine.capture_fail_stage = None;
        engine.capture_fail_after_layer = None;
        engine.reset()?;
    }
    for (native, graphs) in engine
        .qwen
        .as_mut()
        .context("runtime missing")?
        .layers
        .iter_mut()
        .filter_map(|layer| layer.native.as_mut())
        .zip(graphs)
    {
        native.graphs = graphs;
    }
    engine.closure = ready;
    let before = graph_native_state(&engine, true)?;
    engine.capture()?;
    ensure!(
        graph_native_state(&engine, true)? == before,
        "DEFECT ready capture changed state"
    );
    println!(
        "PASS GLM_GRAPH_CAPTURE graphs=84 faults=4 native_state_bits=0 ready_capture_idempotent=true"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "official GLM native FP8 expert hit, eviction, refill and graph dispatch"]
fn glm_graph_expert_tier_gpu() -> Result<()> {
    fn output(
        engine: &mut Engine,
        graphs: Option<&(CudaGraph, CudaGraph)>,
    ) -> Result<(Vec<u16>, usize)> {
        let native = engine.qwen.as_mut().context("runtime missing")?.layers[3]
            .native
            .as_mut()
            .context("native FFN missing")?;
        let s = &engine.device.stream;
        let slots = engine.moe_slots.as_mut().context("tiers missing")?;
        if !slots.request_open {
            slots.begin_staging_request()?;
        }
        slots.begin_token()?;
        let x = matrix(&engine.work.n, s, 0, 1, 4096)?;
        if let Some(pair) = graphs {
            pair.0.launch()?;
        } else {
            native.plans[0].enqueue_route(s, x)?;
        }
        let refills = native.service_tier(s, 1, slots)?;
        if let Some(pair) = graphs {
            pair.1.launch()?;
        } else {
            native.plans[0].run(s, x, &TensorMut(matrix(&engine.work.out, s, 0, 1, 4096)?))?;
        }
        slots.record_all_readers(&engine.device.stream)?;
        slots.finish_token()?;
        let mut values: Vec<u16> = native.plans[0]
            .read_contributions(s)?
            .into_iter()
            .map(bf16::to_bits)
            .collect();
        values.extend(
            s.clone_dtoh(&engine.work.out.slice(..4096))?
                .into_iter()
                .map(bf16::to_bits),
        );
        Ok((values, refills))
    }
    let mut engine = load_composition_engine()?;
    let values: Vec<_> = (0..4096)
        .map(|i| bf16::from_f32(((i * 37) % 251) as f32 / 64.0 - 2.0))
        .collect();
    engine
        .device
        .stream
        .memcpy_htod(&values, &mut engine.work.n.slice_mut(..4096))?;
    let graphs = {
        let s = &engine.device.stream;
        let native = engine.qwen.as_ref().context("runtime missing")?.layers[3]
            .native
            .as_ref()
            .context("native FFN missing")?;
        ensure!(native.slot_layer == 0, "GLM first native layer mapping");
        let plan = &native.plans[0];
        let x = matrix(&engine.work.n, s, 0, 1, 4096)?;
        let y = TensorMut(matrix(&engine.work.out, s, 0, 1, 4096)?);
        (
            crate::backend::cuda::testing::capture(s, || plan.enqueue_route(s, x))?,
            crate::backend::cuda::testing::capture(s, || plan.run(s, x, &y))?,
        )
    };
    let (baseline, initial) = output(&mut engine, None)?;
    let ids = engine.qwen.as_ref().context("runtime missing")?.layers[3]
        .native
        .as_ref()
        .context("native FFN missing")?
        .plans[0]
        .read_route(&engine.device.stream)?
        .0;
    ensure!(ids.len() == 8, "GLM top8 route extent");
    let target = ids[0] as u32;
    let bit_differences = |a: &[u16], b: &[u16]| a.iter().zip(b).filter(|(x, y)| x != y).count();
    let incoming_eager = engine
        .moe_slots
        .as_mut()
        .context("tiers missing")?
        .evict_for_test(0, target)?;
    let (refilled, eager_refills) = output(&mut engine, None)?;
    ensure!(
        eager_refills > 0 && bit_differences(&baseline, &refilled) == 0,
        "DEFECT eager native refill identity"
    );
    let incoming_graph = engine
        .moe_slots
        .as_mut()
        .context("tiers missing")?
        .evict_for_test(0, target)?;
    let (replay, graph_refills) = output(&mut engine, Some(&graphs))?;
    let (hit, hit_refills) = output(&mut engine, Some(&graphs))?;
    ensure!(
        graph_refills > 0
            && hit_refills == 0
            && bit_differences(&baseline, &replay) == 0
            && bit_differences(&baseline, &hit) == 0,
        "DEFECT graph native refill/hit identity"
    );
    engine.qwen.as_mut().context("runtime missing")?.layers[3]
        .native
        .as_mut()
        .context("native FFN missing")?
        .wrong_route = true;
    let (wrong, _) = output(&mut engine, Some(&graphs))?;
    engine.qwen.as_mut().context("runtime missing")?.layers[3]
        .native
        .as_mut()
        .context("native FFN missing")?
        .wrong_route = false;
    let differences = bit_differences(&baseline, &wrong);
    ensure!(differences > 0, "Runner FAIL wrong-slot control escaped");
    let mut signed_zero = baseline.clone();
    signed_zero[0] ^= 0x8000;
    ensure!(
        bit_differences(&baseline, &signed_zero) == 1,
        "Runner FAIL signed-zero control escaped"
    );
    println!(
        "PASS GLM_GRAPH_EXPERT_TIER experts=288 top_k=8 input=[1,4096] contributions=[1,8,4096] output=[1,4096] target={target} incoming={incoming_eager}/{incoming_graph} initial_refills={initial} eager_refills={eager_refills} graph_refills={graph_refills} hit_refills={hit_refills} different_bits=0 signed_zero_control=1 wrong_slot_differences={differences}"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "official GLM mHC eager/graph bit identity"]
fn glm_mhc_decode_bit_identity_gpu() -> Result<()> {
    let root =
        PathBuf::from(std::env::var_os("G1_COMPOSITION_REFERENCE").context("reference missing")?);
    let reference = Reference::load(&root)?;
    let output =
        PathBuf::from(std::env::var_os("G1_COMPOSITION_OUTPUT").context("output missing")?);
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    let mut engine = load_composition_engine()?;
    ensure!(
        engine.graph_decode() && engine.glm_graph_count() == 84,
        "Runner FAIL GLM graph capability"
    );
    let mut eager = Vec::new();
    for graph in [false, true] {
        engine.reset()?;
        engine.prefill(&reference.tokens[..1], None)?;
        for position in 0..8 {
            if position > 0 {
                engine.set_token(reference.tokens[position])?;
                engine.decode(graph, None)?;
            }
            let logits = engine.decode_logits()?;
            ensure!(
                logits.len() == 154880 && logits.iter().all(|v| v.is_finite()),
                "Runner FAIL GLM mHC logits"
            );
            let bits: Vec<_> = logits.iter().map(|v| v.to_bits()).collect();
            if graph {
                ensure!(
                    eager[position] == bits,
                    "DEFECT GLM mHC eager/graph bits position={position}"
                );
            } else {
                eager.push(bits.clone());
            }
            for value in bits {
                file.write_all(&value.to_le_bytes())?;
            }
            println!(
                "PASS GLM_MHC_DECODE graph={graph} position={position} vocab=154880 eager_graph_bits=0"
            );
        }
    }
    file.flush()?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "official GLM graph/eager composition against frozen publisher reference"]
fn glm_graph_composition_gpu() -> Result<()> {
    let root =
        PathBuf::from(std::env::var_os("G1_COMPOSITION_REFERENCE").context("reference missing")?);
    let reference = Reference::load(&root)?;
    let output =
        PathBuf::from(std::env::var_os("G1_COMPOSITION_OUTPUT").context("output missing")?);
    std::fs::create_dir(&output)?;
    let mut engine = load_composition_engine()?;
    ensure!(
        engine.graph_decode() && engine.glm_graph_count() == 84,
        "GLM graph capability missing"
    );
    graph_counts(&engine)?;
    let mut accepted = true;
    for round in 1..=2 {
        engine.reset()?;
        if round == 2 {
            engine.set_token(reference.tokens[17])?;
            engine.step(true)?;
            engine.reset()?;
        }
        let mut round1_eager = if round == 2 {
            let path = output.join("eager-1.fp32");
            ensure!(
                std::fs::metadata(&path)?.len() == 599 * 154880 * 4,
                "Runner FAIL round-1 eager extent"
            );
            Some(BufReader::new(std::fs::File::open(&path)?))
        } else {
            None
        };
        let mut eager = Score::new(
            &root,
            &output.join(format!("eager-{round}.fp32")),
            &reference,
        )?;
        let mut graph = Score::new(
            &root,
            &output.join(format!("graph-{round}.fp32")),
            &reference,
        )?;
        let pos0_checkpoint = GraphStepCheckpoint::save(&engine)?;
        engine.set_token(reference.tokens[0])?;
        engine.decode(false, None)?;
        let expected_pos0 = engine.decode_logits()?;
        let expected_state_pos0 = graph_native_state(&engine, false)?;
        pos0_checkpoint.restore(&mut engine)?;
        engine.set_token(reference.tokens[0])?;
        engine.decode(true, None)?;
        let actual_pos0 = engine.decode_logits()?;
        let actual_state_pos0 = graph_native_state(&engine, false)?;
        let pos0_bit_diffs = expected_pos0
            .iter()
            .zip(&actual_pos0)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let pos0_state_diffs = expected_state_pos0
            .iter()
            .zip(&actual_state_pos0)
            .filter(|(a, b)| a != b)
            .count();
        ensure!(
            pos0_bit_diffs == 0 && pos0_state_diffs == 0,
            "DEFECT GLM position-0 graph decode replay identity"
        );
        pos0_checkpoint.restore(&mut engine)?;
        engine.reset()?;
        engine.prefill(&reference.tokens[..1], None)?;
        let first = engine.decode_logits()?;
        let mut second = None;
        let mut bit_differences = 0usize;
        let mut state_differences = 0usize;
        let mut cross_round_differences = 0usize;
        let mut cross_round_control_detected = round == 1;
        let mut stale_detected = false;
        for position in 0..599 {
            let (expected, actual) = if position == 0 {
                (first.clone(), first.clone())
            } else {
                engine.set_token(reference.tokens[position])?;
                let checkpoint = GraphStepCheckpoint::save(&engine)?;
                let marked = matches!(
                    position,
                    1 | 3
                        | 4
                        | 5
                        | 7
                        | 8
                        | 9
                        | 31
                        | 32
                        | 33
                        | 127
                        | 128
                        | 129
                        | 511
                        | 512
                        | 513
                        | 598
                );
                {
                    let _range =
                        crate::backend::cuda::profile::Range::new(marked, c"glm_eager_decode");
                    engine.decode(false, None)?;
                }
                let expected = engine.decode_logits()?;
                let expected_state = graph_native_state(&engine, false)?;
                checkpoint.restore(&mut engine)?;
                if position == 3 {
                    engine.state.set_sequence(
                        &engine.device.stream,
                        2,
                        1,
                        engine.workspace_rows as u32,
                    )?;
                    engine.decode(true, None)?;
                    stale_detected = graph_native_state(&engine, false)? != expected_state;
                    ensure!(
                        stale_detected,
                        "Runner FAIL stale sequence control was not detected at first completed pool"
                    );
                    checkpoint.restore(&mut engine)?;
                }
                {
                    let _range =
                        crate::backend::cuda::profile::Range::new(marked, c"glm_graph_decode");
                    engine.decode(true, None)?;
                }
                let actual = engine.decode_logits()?;
                let actual_state = graph_native_state(&engine, false)?;
                ensure!(
                    expected_state.len() == actual_state.len(),
                    "Runner FAIL graph state extent"
                );
                let different = expected_state
                    .iter()
                    .zip(&actual_state)
                    .filter(|(a, b)| a != b)
                    .count();
                state_differences += different;
                println!(
                    "GLM_GRAPH_STATE round={round} position={position} bytes={} different_bytes={different}",
                    actual_state.len()
                );
                (expected, actual)
            };
            if let Some(prev) = round1_eager.as_mut() {
                let previous = read_logits(prev, 154880)?;
                cross_round_differences += previous
                    .iter()
                    .zip(&expected)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                if position == 1 {
                    let mut mutated = previous;
                    mutated[0] = f32::from_bits(mutated[0].to_bits() ^ 1);
                    let mutated_diffs = mutated
                        .iter()
                        .zip(&expected)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    ensure!(
                        mutated_diffs > 0,
                        "Runner FAIL cross-round 1-bit mutation control was not detected"
                    );
                    cross_round_control_detected = true;
                }
            }
            bit_differences += actual
                .iter()
                .zip(&expected)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            eager.row(position, &expected)?;
            graph.row(position, &actual)?;
            live_state(&engine, position + 1)?;
            if position == 1 {
                second = Some(expected);
            }
        }
        accepted &= eager.finish(false)?;
        accepted &= graph.finish(false)?;
        let identity = bit_differences == 0
            && state_differences == 0
            && cross_round_differences == 0
            && cross_round_control_detected
            && stale_detected
            && pos0_bit_diffs == 0
            && pos0_state_diffs == 0;
        accepted &= identity;
        println!(
            "{} GLM_GRAPH_COMPOSITION round={round} rows=599 vocab=154880 logit_bit_differences={bit_differences} native_state_different_bytes={state_differences} cross_round_eager_bit_differences={cross_round_differences} cross_round_mutation_detected={cross_round_control_detected} stale_sequence_detected={stale_detected} pos0_bit_differences={pos0_bit_diffs} graph_submissions_per_decode=84",
            if identity { "PASS" } else { "DEFECT" }
        );
        engine.reset()?;
        let reset_pos0_checkpoint = GraphStepCheckpoint::save(&engine)?;
        engine.set_token(reference.tokens[0])?;
        engine.decode(false, None)?;
        let reset_expected_pos0 = engine.decode_logits()?;
        reset_pos0_checkpoint.restore(&mut engine)?;
        engine.set_token(reference.tokens[0])?;
        engine.decode(true, None)?;
        let reset_actual_pos0 = engine.decode_logits()?;
        ensure!(
            reset_expected_pos0
                .iter()
                .zip(&reset_actual_pos0)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "DEFECT graph reset position-0 identity"
        );
        reset_pos0_checkpoint.restore(&mut engine)?;
        engine.reset()?;
        engine.prefill(&reference.tokens[..1], None)?;
        ensure!(
            engine
                .decode_logits()?
                .iter()
                .zip(&first)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "DEFECT graph reset first-token identity"
        );
        println!("PASS GLM_GRAPH_RESET round={round} first_token_bits=0 pos0_replay_bits=0");
        composition_controls(
            &mut engine,
            &reference.tokens,
            &first,
            &second.context("second row missing")?,
        )?;
    }
    composition_chunks(&mut engine, &root, &output, &reference)?;
    ensure!(accepted, "DEFECT GLM graph composition");
    Ok(())
}

#[test]
#[ignore = "GPU GLM DSA sequence publication and append slots"]
fn glm_dsa_publication_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let root = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/glm53-flash-config.json"
    )))?;
    let model = crate::model_spec::ModelSpec::glm5_next(&root, &serde_json::Value::Null)?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let mut state = StateStore::new(&model, 37, s)?;
    ensure!(
        crate::backend::cuda::engine::mixer_state::StateCheckpoint::new(&state, &model, 1, s)
            .is_ok(),
        "DEFECT DSA checkpoint failed"
    );
    let advance = cubin::module(&device.ctx, "q38_common")?.load_function("q38_advance")?;
    state.set_sequence(s, 7, 1, 16)?;
    let meta = state.seq_ref(s)?;
    let null = 0u64;
    unsafe {
        s.launch_builder(&advance)
            .arg(&meta.ptr)
            .arg(&null)
            .arg(&null)
            .launch(grid(1, 1))?;
    }
    let mut mutant = 0;
    for dsa in &state.dsa {
        mutant += usize::from(s.clone_dtoh(&dsa.meta)?[0] != 8);
    }
    ensure!(mutant == 11, "Runner FAIL global-only advance control");
    state.reset(s)?;
    let mut old_assertion_rejections = 0;
    for dsa in &mut state.dsa {
        let meta = s.clone_dtoh(&dsa.meta)?;
        check_reset_meta(&meta, 37)?;
        old_assertion_rejections += usize::from(meta[2] != 0);
        dsa.reset(s)?;
        ensure!(
            check_reset_meta(&s.clone_dtoh(&dsa.meta)?, 37).is_err(),
            "Runner FAIL unscheduled DSA reset control"
        );
    }
    ensure!(
        old_assertion_rejections == 11,
        "Runner FAIL old reset assertion control"
    );
    state.reset(s)?;
    println!(
        "PASS G1_DSA_RESET layers=11 scheduled_key_count=1 completed_prefix=0 old_assertion_rejections={old_assertion_rejections} unscheduled_reset_rejections=11"
    );
    let plan = DsaPlan::new(
        &device.ctx,
        &device.info,
        crate::plan::op_contract::DsaSpec::glm53(),
        37,
        1,
    )?;
    let mut latent = s.alloc_zeros::<bf16>(512)?;
    let packed = s.alloc_zeros::<bf16>(257)?;
    for position in 0..5usize {
        let values: Vec<_> = (0..512)
            .map(|i| bf16::from_f32(((i * 37 + position * 17) % 131) as f32 / 16.0))
            .collect();
        s.memcpy_htod(&values, &mut latent)?;
        let input = DsaAppendInput {
            latent: matrix(&latent, s, 0, 1, 512)?,
            packed: matrix(&packed, s, 0, 1, 257)?,
        };
        for dsa in &state.dsa {
            plan.append(dsa, &input, s)?;
        }
        state.advance_sequence(s, &advance, None, None)?;
        for dsa in &state.dsa {
            let meta = s.clone_dtoh(&dsa.meta)?;
            ensure!(
                meta == [position as i32 + 1, 1, position as i32 + 2, 37, 0, 0, 0, 0]
                    && s.clone_dtoh(&dsa.token_ids.slice(..position + 1))?
                        == (0..=position as i32).collect::<Vec<_>>()
                    && s.clone_dtoh(&dsa.latent.slice(position * 512..(position + 1) * 512))?
                        == values,
                "DEFECT DSA publication/slot at position={position}"
            );
        }
    }
    println!(
        "PASS G1_DSA_PUBLICATION layers=11 steps=5 latent_width=512 metadata_mismatches=0 slot_mismatches=0 incomplete_checkpoint_rejected=true global_only_control={mutant}"
    );
    Ok(())
}

#[test]
#[ignore = "GPU GLM final stream mean at production width"]
fn glm_head_collapse_gpu() -> Result<()> {
    use crate::backend::cuda::ops::mhc;
    use crate::backend::cuda::ops::mhc::hc::HcBinding;
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let stream = &device.stream;
    let (capacity, mult, hidden) = (16, 4, 4096);
    let binding = HcBinding {
        params: mhc::HcParams {
            mult: mult as u32,
            hidden: hidden as u32,
            iters: 20,
            eps: 1e-6,
            norm_eps: 1e-6,
        },
        policy: crate::generate::model::hc_pre_policy(crate::model_spec::Architecture::Glm5Next)?,
        rounding: mhc::HcRounding::PostCombBf16,
        orientation: mhc::HcCombOrientation::Transposed,
        fn_dtype: mhc::HcFnDtype::Bf16,
    };
    let mut runtime = HcRuntime::new(&device.ctx, stream, binding, 1, 1)?;
    runtime.grow(stream, capacity)?;
    let input: Vec<_> = (0..capacity * mult * hidden)
        .map(|i| bf16::from_f32(((i * 37 + 11) % 131) as f32 / 16.0 - 4.0))
        .collect();
    let pre: Vec<_> = (0..capacity * mult)
        .map(|i| (i % mult + 1) as f32 / 8.0)
        .collect();
    let embedded = stream.clone_htod(&input[..capacity * hidden])?;
    runtime.begin_embedded(stream, capacity, &embedded)?;
    let initialized = stream.clone_dtoh(&runtime.stream)?;
    ensure!(
        initialized
            .iter()
            .enumerate()
            .all(|(i, &value)| { value == input[(i / (mult * hidden)) * hidden + i % hidden] }),
        "DEFECT GLM stream embedding broadcast"
    );
    println!(
        "PASS G1_STREAM_INIT rows={capacity} streams={mult} hidden={hidden} bit_mismatches=0 grown_from=1"
    );
    stream.memcpy_htod(&input, &mut runtime.stream)?;
    stream.memcpy_htod(&pre, &mut runtime.mix_pre)?;
    let mut output = stream.alloc_zeros::<bf16>(capacity * hidden)?;
    for rows in [1, 3, 16] {
        runtime.collapse_final(stream, rows, &mut output)?;
        let values = stream.clone_dtoh(&output)?;
        let mut mismatch = 0;
        let mut mutant = 0;
        for row in 0..rows {
            for column in 0..hidden {
                let mut sum = 0.0f32;
                let mut weighted = 0.0f32;
                for copy in 0..mult {
                    let value = input[(row * mult + copy) * hidden + column].to_f32();
                    sum += value;
                    weighted = pre[row * mult + copy].mul_add(value, weighted);
                }
                let expected = bf16::from_f32(sum / mult as f32);
                mismatch += usize::from(values[row * hidden + column] != expected);
                mutant += usize::from(bf16::from_f32(weighted) != expected);
            }
        }
        ensure!(
            mismatch == 0 && mutant > 0,
            "DEFECT GLM head rows={rows} mismatch={mismatch} old_pre_control={mutant}"
        );
        println!(
            "PASS G1_HEAD_MEAN rows={rows} streams={mult} hidden={hidden} bit_mismatches={mismatch} old_pre_control={mutant}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "GPU DSA production index-packing layout"]
fn glm_index_pack_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let stream = &device.stream;
    let capacity = 16;
    let input: Vec<_> = (0..capacity * 257)
        .map(|i| bf16::from_f32(((i * 37 + 11) % 131) as f32 / 16.0 - 4.0))
        .collect();
    let source = stream.clone_htod(&input)?;
    let mut output = GlmDsaOutputs::new(capacity, stream)?;
    for rows in [1, 3, 16] {
        output.pack_index(stream, &source, [0, capacity * 128], rows)?;
        let values = stream.clone_dtoh(&output.packed)?;
        let mut mismatch = 0;
        let mut mutant = 0;
        for row in 0..rows {
            for column in 0..256 {
                let source_index = (column / 128) * capacity * 128 + row * 128 + column % 128;
                mismatch += usize::from(values[row * 257 + column] != input[source_index]);
                mutant += usize::from(input[row * 257 + column] != input[source_index]);
            }
        }
        ensure!(
            mismatch == 0 && mutant > 0,
            "DEFECT DSA packing rows={rows} mismatch={mismatch} old_layout_control={mutant}"
        );
        println!(
            "PASS G1_INDEX_PACK rows={rows} capacity={capacity} key_gate_columns=256 row_pitch=257 bit_mismatches={mismatch} wrong_layout_control={mutant}"
        );
    }
    Ok(())
}

mod layer45;

mod verify;

const ADMIT_PREFILL: usize = 536;
const ADMIT_STEPS: usize = 64;
const ADMIT_R2_SHA: &str = "9c5eb391cc756e43aee6bd95b0877f7f32e0f78c6afeb72dac7b9eb285f231c7";

fn admit_glm_tokens(path: &std::path::Path, sha: &str) -> Result<Vec<u32>> {
    let bytes = std::fs::read(path)?;
    ensure!(
        format!("{:x}", Sha256::digest(&bytes)) == sha,
        "Runner FAIL frozen token integrity"
    );
    let value: serde_json::Value = serde_json::from_slice(&bytes)?;
    let ids: Vec<u32> = serde_json::from_value(value["input_ids"].clone())?;
    ensure!(
        ids.len() == ADMIT_PREFILL + ADMIT_STEPS && ids.iter().all(|&id| id < 154880),
        "Runner FAIL census token shape len={}",
        ids.len()
    );
    Ok(ids)
}

fn admit_glm_engine() -> Result<Engine> {
    crate::test_support::gpu_window("GPU window required")?;
    let model = PathBuf::from(std::env::var_os("FF_GLM_MODEL").context("GLM model missing")?);
    let settings = crate::backend::Settings {
        tree_builder: crate::backend::TreeBuilder::Waves,
        spec_budget: crate::backend::SpecBudget::Chain,
        spec_graph: false,
        draft_model: None,
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::generate::kv::KvFormat::Bf16,
        runtime_dir: Some(PathBuf::from(
            std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("runtime missing")?,
        )),
    };
    // Frozen Cuda(121) table rows are recorded at prefill chunk 4.
    let chunk = matches!(
        crate::backend::cuda::device_info(&crate::backend::cuda::cubin::test_context(0)?)?.arch,
        crate::backend::setup::DeviceArchitecture::Cuda(121)
    )
    .then_some(4);
    // One wave: no resident slot and a pool of one wave; the host tier is pinned to 1618 blocks.
    crate::experts::plan::FORCED_WAVES.set(Some(1));
    crate::experts::plan::pin_host_blocks(Some(1618));
    let loaded = Engine::load(&model, 0, 640, chunk, settings);
    crate::experts::plan::FORCED_WAVES.set(None);
    crate::experts::plan::pin_host_blocks(None);
    let engine = loaded?;
    let geometry = crate::experts::catalogue::ExpertGeometry::from_model(&engine.model_spec)?;
    let budget = engine
        .moe_slots
        .as_ref()
        .context("native slots missing")?
        .budget();
    let resident = budget
        .slots_per_layer
        .iter()
        .filter(|&&count| count > 0)
        .count();
    ensure!(
        geometry.layers == 42
            && geometry.experts == 288
            && geometry.top_k == 8
            && geometry.first_layer == 3
            && engine.config.vocab_size == 154880
            && engine.config.num_hidden_layers == 45
            && budget.host_blocks == 1618
            && budget.slots_total() == 0
            && resident == 0
            && !budget.pinned
            && budget.slot_bytes() == 25_171_968,
        "Runner FAIL live budget host_blocks={} gpu_slots={} resident={resident} pinned={} slot_bytes={}",
        budget.host_blocks,
        budget.slots_total(),
        budget.pinned,
        budget.slot_bytes()
    );
    Ok(engine)
}

use crate::test_support::admit_logit_bits;

use crate::test_support::admit_same_bits;

fn admit_glm_prompt(engine: &mut Engine, tokens: &[u32], prompt: &str) -> Result<()> {
    let geometry = crate::experts::catalogue::ExpertGeometry::from_model(&engine.model_spec)?;
    let budget = engine
        .moe_slots
        .as_ref()
        .context("native slots missing")?
        .budget()
        .clone();
    engine.reset()?;
    engine
        .moe_slots
        .as_mut()
        .context("native slots missing")?
        .set_host_admit(false);
    engine.prefill(&tokens[..ADMIT_PREFILL], None)?;
    let mut off = Vec::with_capacity(ADMIT_STEPS + 1);
    off.push(admit_logit_bits(engine)?);
    for step in 0..ADMIT_STEPS {
        engine.set_token(tokens[ADMIT_PREFILL + step])?;
        engine.decode(false, None)?;
        off.push(admit_logit_bits(engine)?);
        if (step + 1).is_multiple_of(16) {
            println!("ADMIT_ON_MISS prompt={prompt} phase=off step={}", step + 1);
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
    }
    ensure!(
        engine
            .moe_slots
            .as_ref()
            .context("native slots missing")?
            .admit_copies()
            == 0,
        "DEFECT host admission ran with the test switch off"
    );
    engine.reset()?;
    {
        let slots = engine.moe_slots.as_mut().context("native slots missing")?;
        slots.set_host_admit(true);
        slots.arm_route_tape();
    }
    engine.prefill(&tokens[..ADMIT_PREFILL], None)?;
    admit_same_bits(0, &off[0], &admit_logit_bits(engine)?)?;
    for step in 0..ADMIT_STEPS {
        engine.set_token(tokens[ADMIT_PREFILL + step])?;
        engine.decode(false, None)?;
        admit_same_bits(step + 1, &off[step + 1], &admit_logit_bits(engine)?)?;
        if (step + 1).is_multiple_of(16) {
            println!("ADMIT_ON_MISS prompt={prompt} phase=on step={}", step + 1);
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
    }
    let tape = engine
        .moe_slots
        .as_mut()
        .context("native slots missing")?
        .take_route_tape();
    let grouped = crate::backend::cuda::engine::moe::group_route_stamps(
        &tape,
        geometry.layers,
        geometry.experts,
        geometry.top_k,
    )?;
    ensure!(
        grouped.len() == ADMIT_PREFILL + ADMIT_STEPS,
        "Runner FAIL route tape tokens {}",
        grouped.len()
    );
    let replay = crate::experts::runtime::replay_admit_on_miss(
        &geometry,
        &budget,
        &grouped[..ADMIT_PREFILL],
        &grouped[ADMIT_PREFILL..],
    )?;
    let copies = engine
        .moe_slots
        .as_ref()
        .context("native slots missing")?
        .admit_copies();
    ensure!(
        copies == replay.admissions,
        "DEFECT live admissions {copies} replay {}",
        replay.admissions
    );
    let arch = &engine.device.info.arch;
    crate::experts::runtime::assert_frozen_admit(arch, prompt, &replay)?;
    let perturbed =
        crate::experts::runtime::perturb_router_row(&grouped, ADMIT_PREFILL, geometry.experts)?;
    let perturbed_replay = crate::experts::runtime::replay_admit_on_miss(
        &geometry,
        &budget,
        &perturbed[..ADMIT_PREFILL],
        &perturbed[ADMIT_PREFILL..],
    )?;
    ensure!(
        crate::experts::runtime::assert_frozen_admit(arch, prompt, &perturbed_replay).is_err(),
        "DEFECT perturbed router row did not fail frozen admit table for {arch:?}"
    );
    println!(
        "PASS ADMIT_ON_MISS arch={arch:?} prompt={prompt} gpu={} host={} file={} admissions={} copy_bytes={} file_bytes={} file_per_token={} max_layer_admits={} live_copies={copies} control=perturbed_row_rejected",
        replay.gpu_hits,
        replay.host_hits,
        replay.file_hits,
        replay.admissions,
        replay.copy_bytes,
        replay.file_bytes,
        replay.file_per_token,
        replay.max_layer_admits,
    );
    Ok(())
}

#[test]
#[ignore = "official GLM weights; FF_Q38_GPU_WINDOW=granted, FF_GLM_MODEL, FLYINGFISH_RUNTIME_DIR, G1_COMPOSITION_REFERENCE"]
fn glm_admit_on_miss_gpu() -> Result<()> {
    let r2 = admit_glm_tokens(
        &PathBuf::from(std::env::var_os("G1_COMPOSITION_REFERENCE").context("r2 tokens missing")?)
            .join("tokens.json"),
        ADMIT_R2_SHA,
    )?;
    let mut engine = admit_glm_engine()?;
    admit_glm_prompt(&mut engine, &r2, "r2")?;
    println!("PASS ADMIT_ON_MISS model=glm prompts=1 host_blocks=1618 gpu_slots=0");
    Ok(())
}
#[cfg(test)]
use layer45::*;
