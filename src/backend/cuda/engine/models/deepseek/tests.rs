use super::*;
use crate::backend::cuda::env_path;
use crate::backend::cuda::moe::testing;
use crate::backend::cuda::ops::mhc::hc::HcRuntime;
use crate::backend::cuda::ops::mhc::hc::HcSublayerWeights;
use crate::backend::{Head, Input, Mask, Operator, Step};
use crate::generate::model::HcPreSource;
use crate::generate::model::HcStage;
use crate::generate::model::HcSublayer;
use crate::model_spec::Architecture;
use half::bf16;

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn backbone_rms_half_range_and_words_gpu() -> Result<()> {
    let device = Device::new(0)?;
    device.finish_upload()?;
    let s = &device.stream;
    let mut rms = BackboneHalfRms::new(&device.ctx, s, true)?;
    let width = 5120usize;
    let meta = s.clone_htod(&[0i32, 1, 1, 2, 1, 0, 0, 0])?;
    let seq = SeqRef {
        ptr: meta.device_ptr(s).0,
    };
    let one = bf16::from_f32(1.0);
    let mut gain = vec![one; width];
    gain[1] = bf16::from_f32(-1.0);
    crate::format::tensors::bf16_table_to_runtime_half("layers.0.attn_norm.weight", &mut gain)?;
    assert_eq!(gain[0].to_bits(), 0x3c00);
    let weights = s.clone_htod(&gain)?;
    let weight = view(&weights, s, 0, [width as u32], [1])?;
    let mut src = vec![one; 2 * width];
    let x = s.clone_htod(&src)?;
    let mut out = s.clone_htod(&vec![bf16::from_f32(7.0); 2 * width])?;
    for (physical_half, positive, negative) in [(true, 0x3c00, 0xbc00), (false, 0x3f80, 0xbf80)] {
        rms.run(s, seq, &x, weight, &mut out, (2, 1e-6, physical_half))?;
        rms.check(s)?;
        let result = s.clone_dtoh(&out)?;
        assert_eq!(
            (result[0].to_bits(), result[1].to_bits()),
            (positive, negative)
        );
        assert!(result[width..].iter().all(|v| v.to_f32() == 7.0));
    }
    for eps in [0.0, f32::NAN] {
        assert!(
            rms.run(s, seq, &x, weight, &mut out, (1, eps, false))
                .is_err()
        );
    }
    let mut strided = weight;
    strided.stride = [2];
    assert!(
        rms.run(s, seq, &x, strided, &mut out, (1, 1e-6, true))
            .is_err()
    );
    assert!(
        rms.run(s, seq, &x, weight, &mut out, (usize::MAX, 1e-6, true))
            .is_err()
    );
    src[0] = bf16::from_f32(65536.0);
    let x = s.clone_htod(&src)?;
    rms.run(s, seq, &x, weight, &mut out, (1, 1e-6, false))?;
    assert_eq!(s.clone_dtoh(&rms.fault)?, [1]);
    assert!(
        s.clone_dtoh(&out)?[..width]
            .iter()
            .all(|v| v.to_bits() == 0)
    );
    rms.clear_fault(s)?;
    rms.check(s)?;
    src.fill(bf16::ZERO);
    src[0] = one;
    let x = s.clone_htod(&src)?;
    gain[0] = bf16::from_bits(half::f16::from_f32(65280.0).to_bits());
    let weights = s.clone_htod(&gain)?;
    rms.run(
        s,
        seq,
        &x,
        view(&weights, s, 0, [width as u32], [1])?,
        &mut out,
        (1, 1e-6, true),
    )?;
    assert_eq!(s.clone_dtoh(&rms.fault)?, [2]);
    assert!(rms.check(s).is_err());
    rms.check(s)?;
    src.fill(one);
    let x = s.clone_htod(&src)?;
    let boundary = half::f16::from_f32(65440.0).to_bits();
    gain[0] = bf16::from_bits(boundary);
    gain[1] = bf16::from_bits(boundary | 0x8000);
    let weights = s.clone_htod(&gain)?;
    let weight = view(&weights, s, 0, [width as u32], [1])?;
    rms.run(s, seq, &x, weight, &mut out, (1, 1e-12, true))?;
    rms.check(s)?;
    let result = s.clone_dtoh(&out)?;
    assert_eq!(
        (result[0].to_bits(), result[1].to_bits()),
        (boundary, boundary | 0x8000)
    );
    rms.run(s, seq, &x, weight, &mut out, (1, 1e-12, false))?;
    assert_eq!(s.clone_dtoh(&rms.fault)?, [2]);
    let result = s.clone_dtoh(&out)?;
    assert_eq!((result[0].to_bits(), result[1].to_bits()), (0, 0));
    assert!(rms.check(s).is_err());
    let mut replay_input = s.clone_htod(&vec![one; width])?;
    let graph = super::super::super::moe::graphs::record_stream(s, || {
        rms.clear_fault(s)?;
        rms.run(s, seq, &replay_input, weight, &mut out, (1, 1e-12, true))
    })?;
    graph.upload()?;
    for v in [one, bf16::NAN, bf16::INFINITY, bf16::NEG_INFINITY, one] {
        s.memcpy_htod(&[v], &mut replay_input.slice_mut(..1))?;
        graph.launch()?;
        if v.is_finite() {
            rms.check(s)?;
            assert_eq!(s.clone_dtoh(&out.slice(..1))?[0].to_bits(), boundary);
        } else {
            assert_eq!(s.clone_dtoh(&rms.fault)?, [1]);
            let error = rms.check(s).unwrap_err().to_string();
            assert!(error.contains("DeepSeek RMS activation") && error.contains("flags 1"));
        }
    }
    let name = "layers.0.ffn_norm.weight";
    let mut invalid = [bf16::from_f32(65536.)];
    assert!(
        crate::format::tensors::bf16_table_to_runtime_half(name, &mut invalid)
            .unwrap_err()
            .to_string()
            .contains(name)
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn backbone_last_head_physical_words_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let s = device.stream.clone();
    let ops = Ops::new(&device.ctx)?;
    let closure = Rc::new(crate::backend::cuda::engine::closure::Closure::new(
        false,
        "half head".into(),
    ));
    let mut blas = Blas::new(&device, &ops, &std::env::temp_dir(), closure)?;
    blas.qualify_stored_operand(crate::backend::setup::DeviceArchitecture::Cuda(75));
    assert!(!blas.bf16_row_family());
    let (v, h) = (129280, 5120);
    blas.prepare_wide_f32(1, v, h, false)?;
    let mut head = s.alloc_zeros::<bf16>(v * h)?;
    for (token, col, value) in [
        (7, 0, 1.),
        (4099, 1, 256.),
        (v - 1, 0, -4.),
        (14, 2, 1.),
        (15, 3, 1.),
        (16, 4, 1.),
    ] {
        let mut bytes = bf16::from_f32(value).to_le_bytes();
        crate::format::tensors::bf16_weight_to_fp16("head.weight", &mut bytes, false)?;
        let word = bf16::from_le_bytes(bytes);
        let index = token * h + col;
        s.memcpy_htod(&[word], &mut head.slice_mut(index..index + 1))?;
    }
    assert_eq!(
        s.clone_dtoh(&head.slice(7 * h..7 * h + 1))?[0].to_bits(),
        0x3c00
    );
    for invalid in [65536., f32::NAN, f32::NEG_INFINITY] {
        let mut bytes = bf16::from_f32(invalid).to_le_bytes();
        assert!(
            crate::format::tensors::bf16_weight_to_fp16("head.weight", &mut bytes, false)
                .unwrap_err()
                .to_string()
                .contains("head.weight")
        );
    }
    let physical = |n| bf16::from_bits(half::f16::from_f32(n).to_bits());
    let mut rows = vec![physical(0.0); 2 * h];
    rows[0] = physical(9.);
    rows[h..h + 5].copy_from_slice(&[
        physical(1.),
        physical(512.),
        physical(65280.),
        physical(-0.),
        bf16::from_bits(1),
    ]);
    let mut normed = s.clone_htod(&rows)?;
    let mut logits = s.alloc_zeros(v)?;
    for wrong in [(0, h, v), (3, h, v), (2, h, v - 1), (usize::MAX, h, v)] {
        assert!(half_last_logits(&blas, &s, (&normed, &head), wrong, &mut logits).is_err());
    }
    half_last_logits(&blas, &s, (&normed, &head), (2, h, v), &mut logits)?;
    let got = s.clone_dtoh(&logits)?;
    for (token, &value) in got.iter().enumerate() {
        let expected = match token {
            7 => 1.,
            4099 => 131072.,
            last if last == v - 1 => -4.,
            14 => 65280.,
            16 => half::f16::from_bits(1).to_f32(),
            _ => 0.,
        };
        assert_eq!(value, expected);
    }
    assert_eq!(got[4099] - got[7], 131071.);
    let one = bf16::from_f32(1.);
    let mut input = s.clone_htod(&vec![one; 2 * h])?;
    let mut gain = vec![physical(1.); h];
    gain[1] = physical(512.);
    gain[2] = physical(65280.);
    let gains = s.clone_htod(&gain)?;
    let weight = view(&gains, &s, 0, [h as u32], [1])?;
    let meta = s.clone_htod(&[0i32, 2, 2, 2, 1, 0, 0, 0])?;
    let seq = SeqRef {
        ptr: meta.device_ptr(&s).0,
    };
    let mut rms = BackboneHalfRms::new(&device.ctx, &s, true)?;
    device.finish_upload()?;
    let graph = super::super::super::moe::graphs::record_stream(&s, || {
        rms.clear_fault(&s)?;
        rms.run(
            &s,
            seq,
            &input,
            weight,
            &mut normed,
            (2, 1e-12, rms.ordinary_head),
        )?;
        half_last_logits(&blas, &s, (&normed, &head), (2, h, v), &mut logits)
    })?;
    graph.upload()?;
    for value in [1., f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -65536., 1.] {
        s.memcpy_htod(&[bf16::from_f32(value)], &mut input.slice_mut(h..h + 1))?;
        graph.launch()?;
        if value == 1. {
            rms.check(&s)?;
            let got = s.clone_dtoh(&logits)?;
            assert_eq!((got[7], got[4099], got[14]), (1., 131072., 65280.));
        } else {
            let message = rms.check(&s).unwrap_err().to_string();
            assert!(message.contains("DeepSeek RMS activation") && message.contains("flags 1"));
            assert!(s.clone_dtoh(&logits)?.iter().all(|v| *v == 0.));
        }
    }
    Ok(())
}

#[derive(serde::Deserialize)]
struct CompositionRow {
    top1: usize,
    margin: f64,
    spread: f64,
    nll: Vec<f64>,
}

impl CompositionRow {
    fn id_defect(&self, candidate: usize) -> bool {
        self.margin > self.spread && candidate != self.top1
    }
}

#[derive(serde::Deserialize)]
struct CompositionReference {
    revision: String,
    shape: [usize; 2],
    arms: Vec<String>,
    tokens: Vec<u32>,
    rows: Vec<CompositionRow>,
    nll_path_spread: f64,
    nll_limit: f64,
}

fn composition_nll(logits: &[f32], target: usize) -> Result<f64> {
    ensure!(
        target < logits.len() && logits.iter().all(|v| v.is_finite()),
        "Runner FAIL composition logit extent/non-finite value"
    );
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    Ok(max
        + logits
            .iter()
            .map(|&v| (f64::from(v) - max).exp())
            .sum::<f64>()
            .ln()
        - f64::from(logits[target]))
}

struct CompositionScore<'a> {
    reference: &'a CompositionReference,
    readers: Vec<std::io::BufReader<std::fs::File>>,
    output: std::io::BufWriter<std::fs::File>,
    nll: f64,
    id_defects: usize,
    exempt: usize,
    control_defects: usize,
    first_exit: Option<usize>,
}

impl<'a> CompositionScore<'a> {
    fn new(root: &Path, output: &Path, reference: &'a CompositionReference) -> Result<Self> {
        let mut readers = Vec::new();
        for arm in &reference.arms {
            let file = std::fs::File::open(root.join(format!("{arm}.f32")))?;
            ensure!(
                file.metadata()?.len() == (reference.shape.iter().product::<usize>() * 4) as u64,
                "Runner FAIL {arm} composition reference byte extent"
            );
            readers.push(std::io::BufReader::new(file));
        }
        Ok(Self {
            reference,
            readers,
            output: std::io::BufWriter::new(std::fs::File::create_new(output)?),
            nll: 0.0,
            id_defects: 0,
            exempt: 0,
            control_defects: 0,
            first_exit: None,
        })
    }

    fn row(&mut self, position: usize, logits: &[f32]) -> Result<()> {
        use std::io::{Read, Write};
        let reference = &self.reference.rows[position];
        ensure!(
            logits.len() == self.reference.shape[1],
            "composition vocabulary extent"
        );
        let nll = composition_nll(logits, self.reference.tokens[position + 1] as usize)?;
        for value in logits {
            self.output.write_all(&value.to_le_bytes())?;
        }
        self.nll += nll;
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.select_nth_unstable_by(1, |&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        let top1 = order[0];
        let margin = f64::from(logits[order[0]]) - f64::from(logits[order[1]]);
        let required = reference.margin > reference.spread;
        let defect = reference.id_defect(top1);
        self.id_defects += usize::from(defect);
        self.exempt += usize::from(!required);
        // The control rotates the reference vocabulary by one label.
        self.control_defects +=
            usize::from(reference.id_defect((reference.top1 + 1) % logits.len()));
        let mut distances = Vec::new();
        for reader in &mut self.readers {
            let mut bytes = vec![0u8; logits.len() * 4];
            reader.read_exact(&mut bytes)?;
            let mut max = 0.0f64;
            let mut squares = 0.0;
            for (&got, raw) in logits.iter().zip(bytes.as_chunks::<4>().0) {
                let want = f32::from_le_bytes(*raw);
                ensure!(want.is_finite(), "Runner FAIL non-finite reference logits");
                let delta = (f64::from(got) - f64::from(want)).abs();
                max = max.max(delta);
                squares += delta * delta;
            }
            distances.push((max, (squares / logits.len() as f64).sqrt()));
        }
        if distances[0].0 > reference.spread && self.first_exit.is_none() {
            self.first_exit = Some(position);
        }
        println!(
            "COMPOSITION_ROW position={position} nll={nll:.12e} reference_nll={:.12e} id={top1} reference_id={} margin={margin:.12e} reference_margin={:.12e} path_spread={:.12e} required={required} id_defect={defect} distances_max_rms={distances:?}",
            reference.nll[0], reference.top1, reference.margin, reference.spread
        );
        Ok(())
    }

    fn finish(&mut self, informational: bool) -> Result<bool> {
        use std::io::Write;
        self.output.flush()?;
        let rows = self.reference.rows.len() as f64;
        let reference_mean = self.reference.rows.iter().map(|r| r.nll[0]).sum::<f64>() / rows;
        let delta = self.nll / rows - reference_mean;
        let pass = delta.abs() <= self.reference.nll_limit && self.id_defects == 0;
        println!(
            "{} COMPOSITION informational={informational} within_primary_limits={pass} rows={} mean_nll={:.12e} reference_nll={reference_mean:.12e} delta={delta:.12e} limit={:.12e} id_defects={} exempt={} first_logit_exit_diagnostic={:?} vocabulary_rotation_control_detected={}",
            if informational {
                "DIAGNOSTIC"
            } else if pass {
                "PASS"
            } else {
                "DEFECT"
            },
            self.reference.rows.len(),
            self.nll / rows,
            self.reference.nll_limit,
            self.id_defects,
            self.exempt,
            self.first_exit,
            self.control_defects
        );
        Ok(pass && self.control_defects > 0)
    }
}

#[test]
fn expert_admission_counts_the_allocated_state_once() -> Result<()> {
    let (mib, gib) = (1usize << 20, 1usize << 30);
    let total = 24 * gib;
    let slot = 18_874_368;
    let (dense, workspace, scratch) = (6 * gib, 300 * mib, 40 * mib);
    let state = 700 * mib;
    // Free read after the state's 700 MiB were allocated.
    let free = 23 * gib - state;
    let held = total / 16 + dense + workspace + scratch + 512 * mib;
    let admitted = admitted_expert_slots((free, total), (dense, workspace, 0, scratch), slot)?;
    assert_eq!(admitted, (free - held) / slot);
    // Planted mutant: the state charged again lowers admission by 39 whole slots.
    let charged_twice = (free - held - state) / slot;
    assert_eq!((admitted, admitted - charged_twice), (795, 39));
    let shared_prefill = w8a8::SharedPrefillWorkspace::bytes(4096, 5120, 2304)?;
    let batched = admitted_expert_slots(
        (free, total),
        (dense, workspace, shared_prefill, scratch),
        slot,
    )?;
    assert_eq!(shared_prefill, 4096 * 7656);
    assert_eq!(batched, (free - held - shared_prefill) / slot);
    assert!(batched < admitted);
    assert!(
        admitted_expert_slots((held - 1, total), (dense, workspace, 0, scratch), slot).is_err()
    );
    Ok(())
}

#[test]
fn composition_score_detects_vocab_shift_and_nll_drift() -> Result<()> {
    let logits = [2.0, 1.0, -1.0];
    let reference = composition_nll(&logits, 0)?;
    let shifted = composition_nll(&[-1.0, 2.0, 1.0], 0)?;
    assert!(shifted - reference > 2.0);
    assert!((composition_nll(&[102.0, 101.0, 99.0], 0)? - reference).abs() < 1e-12);
    let mut row = CompositionRow {
        top1: 0,
        margin: 1.0,
        spread: 0.5,
        nll: vec![reference],
    };
    assert!(row.id_defect(1));
    assert!(!row.id_defect(0));
    row.spread = 1.0;
    assert!(!row.id_defect(1));
    Ok(())
}

fn composition_live_state(engine: &Engine, end: usize, rows: usize) -> Result<()> {
    engine
        .deepseek_mixer
        .as_ref()
        .context("composition native mixer unbound")?
        .check_decode_ready()?;
    ensure!(
        engine.decode.is_none(),
        "composition bound a generic decode executor"
    );
    let s = &engine.device.stream;
    let engram = engine
        .deepseek_engram
        .as_ref()
        .context("composition Engram unbound")?;
    ensure!(
        engram.prepared == Some((end - rows, rows)),
        "composition Engram preparation did not advance"
    );
    let state = engine
        .state
        .compressed
        .as_ref()
        .context("composition compressed state unbound")?;
    let generation = s.clone_dtoh(&state.generation)?[0];
    for kv in &state.kv {
        let count = s.clone_dtoh(&kv.count)?[0] as usize;
        let cursor = s.clone_dtoh(&kv.cursor)?[0] as usize;
        let ticket = s.clone_dtoh(&kv.ticket)?;
        ensure!(
            count == end / kv.ratio
                && cursor == end
                && ticket == [kv.owner as u32, generation, end as u32, count as u32],
            "composition KV owner {} did not publish live state at {end}",
            kv.owner
        );
    }
    let selection_rows = engine
        .model_spec
        .deepseek_v41
        .as_ref()
        .context("DSA geometry missing")?
        .selection
        .index_topk as usize;
    for selection in &state.index {
        let mapping = state.owners[selection.owner].context("composition owner mapping absent")?;
        let ticket = s.clone_dtoh(&selection.ticket)?;
        ensure!(
            ticket
                == [
                    selection.owner as u32,
                    mapping.kv as u32,
                    generation,
                    (end - rows) as u32,
                    end as u32
                ],
            "composition selection owner {} did not advance",
            selection.owner
        );
        let ids = s.clone_dtoh(
            &selection
                .positions
                .slice((rows - 1) * selection_rows..rows * selection_rows),
        )?;
        let count = end / mapping.ratio;
        ensure!(
            ids.iter()
                .all(|&id| id == -1 || (id >= 0 && (id as usize) < count)),
            "composition selection references unpublished state"
        );
    }
    println!(
        "COMPOSITION_LIVE_STATE end={end} rows={rows} kv_owners={} index_owners={} engram_prepared=true native_mixer=true generic_decode=false",
        state.kv.len(),
        state.index.len()
    );
    Ok(())
}

#[cfg(feature = "cuda")]
pub(super) fn composition_native_state(engine: &Engine) -> Result<Vec<u8>> {
    let s = &engine.device.stream;
    let mut bytes = Vec::new();
    macro_rules! integers {
        ($values:expr) => {
            for value in $values {
                bytes.extend_from_slice(&(value as u32).to_le_bytes());
            }
        };
    }
    macro_rules! floats {
        ($values:expr) => {
            for value in $values {
                bytes.extend_from_slice(&value.to_bits().to_le_bytes());
            }
        };
    }
    integers!([engine.position]);
    integers!(s.clone_dtoh(&engine.work.token)?);
    integers!(s.clone_dtoh(&engine.work.position)?);
    integers!(s.clone_dtoh(&engine.work.length)?);
    integers!(s.clone_dtoh(engine.state.sequence.as_ref().context("sequence missing")?)?);
    for ring in &engine.state.latent {
        bytes.extend(s.clone_dtoh(&ring.codes)?);
        bytes.extend(s.clone_dtoh(&ring.scales)?);
    }
    let state = engine
        .state
        .compressed
        .as_ref()
        .context("compressed state missing")?;
    integers!(s.clone_dtoh(&state.generation)?);
    for kv in &state.kv {
        integers!([kv.owner]);
        integers!(s.clone_dtoh(&kv.count)?);
        integers!(s.clone_dtoh(&kv.cursor)?);
        integers!(s.clone_dtoh(&kv.ticket)?);
        for values in [&kv.codes, &kv.scales, &kv.index_codes, &kv.index_scales] {
            bytes.extend(s.clone_dtoh(values)?);
        }
        floats!(s.clone_dtoh(&kv.tail_values)?);
        floats!(s.clone_dtoh(&kv.tail_scores)?);
    }
    for selection in &state.index {
        integers!(s.clone_dtoh(&selection.ticket)?);
        integers!(s.clone_dtoh(&selection.positions)?);
    }
    integers!(s.clone_dtoh(&state.candidate_ticket)?);
    integers!(s.clone_dtoh(&state.candidates)?);
    let hc = engine.hc.as_ref().context("mHC missing")?;
    floats!(s.clone_dtoh(&hc.stream)?);
    for values in [&hc.mix_pre, &hc.mix_post, &hc.mix_comb] {
        floats!(s.clone_dtoh(values)?);
    }
    for values in [&hc.carry, &hc.attn_pre].into_iter().flatten() {
        floats!(s.clone_dtoh(values)?);
    }
    let engram = engine.deepseek_engram.as_ref().context("Engram missing")?;
    bytes.extend(s.clone_dtoh(&engram.mask.device)?);
    for layer in &engram.layers {
        bytes.extend(s.clone_dtoh(&layer.records)?);
    }
    integers!([u32::from(engram.prepared.is_some())]);
    if let Some((position, rows)) = engram.prepared {
        integers!([position, rows]);
    }
    let ffn = engine.deepseek_ffn.as_ref().context("FFN missing")?;
    integers!(s.clone_dtoh(&ffn.ids)?);
    floats!(s.clone_dtoh(&ffn.route_weights)?);
    integers!([engine.pending_token.unwrap_or(u32::MAX)]);
    integers!(engine.committed_prefix_ids.iter().copied());
    engram.service.write_history(&mut bytes)?;
    Ok(bytes)
}

#[cfg(feature = "cuda")]
fn composition_capture_faults(engine: &mut Engine) -> Result<()> {
    let graphs = std::mem::take(&mut engine.deepseek_ffn.as_mut().context("FFN missing")?.graphs);
    let ready = engine.closure.clone();
    for stage in [
        Some(CaptureFault::Begin),
        Some(CaptureFault::End),
        Some(CaptureFault::Instantiate),
        None,
    ] {
        engine.closure = Rc::new(crate::backend::cuda::engine::closure::Closure::new(
            false,
            "fixed capture fault gate".into(),
        ));
        engine.closure.freeze_fixed()?;
        engine.capture_fail_stage = stage;
        engine.capture_fail_after_layer = if stage.is_none() { Some((1, 1)) } else { None };
        let before = composition_native_state(engine)?;
        let result = engine.capture_deepseek();
        ensure!(
            result.is_err()
                && engine.poisoned
                && engine
                    .deepseek_ffn
                    .as_ref()
                    .context("FFN missing")?
                    .graphs
                    .is_empty(),
            "capture fault did not poison/dispose"
        );
        ensure!(
            composition_native_state(engine)? == before,
            "capture fault changed native state"
        );
        ensure!(
            engine.advance(false, None).is_err(),
            "capture fault permitted decode"
        );
        println!(
            "COMPOSITION_CAPTURE_CONTROL stage={stage:?} state_bits=0 unpublished=true poisoned=true PASS"
        );
        engine.capture_fail_stage = None;
        engine.capture_fail_after_layer = None;
        engine.reset()?;
    }
    engine.closure = Rc::new(crate::backend::cuda::engine::closure::Closure::new(
        false,
        "fixed capture success gate".into(),
    ));
    engine.closure.freeze_fixed()?;
    let before = composition_native_state(engine)?;
    engine.capture_deepseek()?;
    ensure!(
        composition_native_state(engine)? == before
            && engine
                .deepseek_ffn
                .as_ref()
                .context("FFN missing")?
                .graphs
                .len()
                == engine.config.num_hidden_layers,
        "successful capture changed state or published an incomplete vector"
    );
    let ffn = engine.deepseek_ffn.as_mut().context("FFN missing")?;
    let handles: Vec<_> = ffn
        .graphs
        .iter()
        .map(|(a, b)| (a.cu_graph_exec(), b.cu_graph_exec()))
        .collect();
    let slots = engine.moe_slots.as_mut().context("missing slots")?;
    let opened = !slots.request_open;
    if opened {
        slots.begin_staging_request()?;
    }
    slots.begin_token()?;
    let failure =
        ffn.take_replay_graphs(1, engine.config.num_hidden_layers, || slots.begin_token());
    ensure!(failure.is_err(), "open token passed graph preflight");
    ensure!(
        ffn.graphs
            .iter()
            .map(|(a, b)| (a.cu_graph_exec(), b.cu_graph_exec()))
            .eq(handles),
        "preflight dropped live graph handles"
    );
    slots.finish_token()?;
    if opened {
        slots.end_request()?;
    }
    println!("PASS COMPOSITION_CAPTURE_SUCCESS raw_state_bits=0 complete_vector=true");
    engine.deepseek_ffn.as_mut().context("FFN missing")?.graphs = graphs;
    engine.closure = ready;
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA graphs"]
fn graph_preflight_preserves_replay_shapes_gpu() -> Result<()> {
    use cudarc::driver::sys;
    let config = serde_json::from_str(include_str!(
        "../../../../../../tests/data/deepseek41-flash-config.json"
    ))?;
    let spec = ModelSpec::deepseek_v41(&config, &serde_json::Value::Null)?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let mut ffn = DeepseekFfn::new(&device.ctx, s, &spec, 1, 4)?;
    let mut sentinel = s.clone_htod(&[37u32])?;
    let sentinel_ptr = sentinel.device_ptr(s).0;
    s.synchronize()?;
    let record = || -> Result<CudaGraph> {
        s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        unsafe { crate::backend::cuda::engine::copy::memset_words(sentinel_ptr, 0, 1, s)? };
        crate::backend::cuda::ops::linear::skinny_fault::end_capture(
            s.clone(),
            sys::CUgraphInstantiate_flags(0),
        )?
        .context("empty sentinel capture")
    };
    for rows in 1..=4 {
        let mut bank = Vec::new();
        for _ in 0..40 {
            bank.push((record()?, record()?));
        }
        if rows == 1 {
            ffn.graphs = bank;
        } else {
            ffn.verify_graphs.insert(rows, bank);
        }
    }
    for rows in 1..=4 {
        let bank = if rows == 1 {
            &ffn.graphs
        } else {
            &ffn.verify_graphs[&rows]
        };
        let original = bank
            .iter()
            .map(|(a, b)| (a.cu_graph_exec(), b.cu_graph_exec()))
            .collect::<Vec<_>>();
        assert!(
            ffn.take_replay_graphs(rows, 40, || anyhow::bail!("token already open"))
                .is_err()
        );
        assert!(
            ffn.take_replay_graphs(rows, 39, || panic!("invalid shape reached token preflight"))
                .is_err()
        );
        assert_eq!(s.clone_dtoh(&sentinel)?, [37]);
        let live = ffn.take_replay_graphs(rows, 40, || Ok(()))?;
        assert!(
            live.iter()
                .map(|(a, b)| (a.cu_graph_exec(), b.cu_graph_exec()))
                .eq(original)
        );
        live[0].0.launch()?;
        assert_eq!(s.clone_dtoh(&sentinel)?, [0]);
        s.memcpy_htod(&[37], &mut sentinel)?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn composition_graph_counts(engine: &Engine) -> Result<()> {
    use cudarc::driver::sys::{self, CUgraphNodeType as Kind};
    fn visit(
        graph: sys::CUgraph,
        kinds: &mut std::collections::BTreeMap<String, usize>,
        kernels: &mut std::collections::BTreeMap<String, usize>,
    ) -> Result<()> {
        let mut count = 0;
        unsafe {
            sys::cuGraphGetNodes(graph, std::ptr::null_mut(), &mut count).result()?;
        }
        let mut nodes = vec![std::ptr::null_mut(); count];
        unsafe {
            sys::cuGraphGetNodes(graph, nodes.as_mut_ptr(), &mut count).result()?;
        }
        for node in nodes.into_iter().take(count) {
            let mut kind = Kind::CU_GRAPH_NODE_TYPE_EMPTY;
            unsafe {
                sys::cuGraphNodeGetType(node, &mut kind).result()?;
            }
            *kinds.entry(format!("{kind:?}")).or_default() += 1;
            if kind == Kind::CU_GRAPH_NODE_TYPE_KERNEL {
                let mut params = unsafe { std::mem::zeroed() };
                unsafe {
                    sys::cuGraphKernelNodeGetParams_v2(node, &mut params).result()?;
                }
                let mut name = std::ptr::null();
                unsafe {
                    if params.func.is_null() {
                        ensure!(!params.kern.is_null(), "graph node has no kernel handle");
                        sys::cuKernelGetName(&mut name, params.kern).result()?;
                    } else {
                        sys::cuFuncGetName(&mut name, params.func).result()?;
                    }
                }
                ensure!(!name.is_null(), "graph kernel name missing");
                let name = unsafe { std::ffi::CStr::from_ptr(name) }.to_str()?;
                *kernels.entry(name.to_owned()).or_default() += 1;
            } else if kind == Kind::CU_GRAPH_NODE_TYPE_GRAPH {
                let mut child = std::ptr::null_mut();
                unsafe {
                    sys::cuGraphChildGraphNodeGetGraph(node, &mut child).result()?;
                }
                visit(child, kinds, kernels)?;
            }
        }
        Ok(())
    }
    let ffn = engine.deepseek_ffn.as_ref().context("graph FFN missing")?;
    ensure!(
        ffn.graphs.len() == engine.config.num_hidden_layers,
        "incomplete graph vector"
    );
    let mut totals = std::collections::BTreeMap::<String, usize>::new();
    let mut kernels = std::collections::BTreeMap::new();
    for (layer, pair) in ffn.graphs.iter().enumerate() {
        for (part, graph) in [("prefix", &pair.0), ("suffix", &pair.1)] {
            let mut kinds = std::collections::BTreeMap::new();
            visit(graph.cu_graph(), &mut kinds, &mut kernels)?;
            println!(
                "DEEPSEEK_GRAPH_NODES layer={layer} part={part} kinds={}",
                serde_json::to_string(&kinds)?
            );
            for (kind, count) in kinds {
                *totals.entry(kind).or_default() += count;
            }
        }
    }
    println!(
        "DEEPSEEK_GRAPH_NODES_TOTAL submissions={} kinds={} kernels={}",
        ffn.graphs.len() * 2,
        serde_json::to_string(&totals)?,
        serde_json::to_string(&kernels)?
    );
    Ok(())
}

pub(super) fn composition_state(
    engine: &Engine,
    end: usize,
    rows: usize,
    output: &mut impl std::io::Write,
) -> Result<()> {
    macro_rules! host {
        ($values:expr) => {{
            for value in $values {
                output.write_all(&value.to_le_bytes())?;
            }
        }};
    }
    let s = &engine.device.stream;
    macro_rules! device {
        ($values:expr) => {
            host!(s.clone_dtoh($values)?)
        };
    }
    host!([
        end as u64,
        rows as u64,
        engine.position as u64,
        engine.pending_token.map(u64::from).unwrap_or(u64::MAX)
    ]);
    host!([engine.committed_prefix_ids.len() as u64]);
    host!(&engine.committed_prefix_ids);
    device!(engine.state.sequence.as_ref().context("sequence absent")?);
    device!(&engine.work.position);
    device!(&engine.work.length);
    for ring in &engine.state.latent {
        device!(&ring.codes);
        device!(&ring.scales);
    }
    let state = engine
        .state
        .compressed
        .as_ref()
        .context("compressed state absent")?;
    let generation = s.clone_dtoh(&state.generation)?[0];
    for kv in &state.kv {
        let count = s.clone_dtoh(&kv.count)?[0] as usize;
        let extent = engine.capacity / kv.ratio;
        for values in [&kv.codes, &kv.scales, &kv.index_codes, &kv.index_scales] {
            device!(&values.slice(..count * (values.len() / extent)));
        }
        device!(&kv.count);
        device!(&kv.cursor);
        let mut ticket = s.clone_dtoh(&kv.ticket)?;
        ensure!(
            ticket == [kv.owner as u32, generation, end as u32, count as u32],
            "invalid state KV ticket"
        );
        ticket[1] = 0;
        host!(ticket);
        device!(&kv.tail_values);
        device!(&kv.tail_scores);
    }
    for selection in &state.index {
        device!(
            &selection
                .positions
                .slice(..rows * (selection.positions.len() / state.rows))
        );
        let mut ticket = s.clone_dtoh(&selection.ticket)?;
        ensure!(
            ticket[2] == generation && ticket[3] == (end - rows) as u32 && ticket[4] == end as u32,
            "invalid state selection ticket"
        );
        ticket[2] = 0;
        host!(ticket);
    }
    device!(
        &state
            .candidates
            .slice(..rows * (state.candidates.len() / state.rows))
    );
    let mut ticket = s.clone_dtoh(&state.candidate_ticket)?;
    ensure!(
        ticket[2] == generation && ticket[3] == (end - rows) as u32 && ticket[4] == end as u32,
        "invalid state candidate ticket"
    );
    ticket[2] = 0;
    host!(ticket);
    let hc = engine.hc.as_ref().context("mHC absent")?;
    device!(
        &hc.stream
            .slice(..rows * (hc.stream.len() / engine.workspace_rows))
    );
    for value in [&hc.carry, &hc.attn_pre].into_iter().flatten() {
        device!(&value.slice(..rows * (value.len() / engine.workspace_rows)));
    }
    engine
        .deepseek_engram
        .as_ref()
        .context("Engram absent")?
        .service
        .write_history(output)?;
    Ok(())
}

#[test]
#[ignore = "full-model composition; clean isolated-layer gates and live compressed-state binding required"]
fn deepseek_composition_gpu() -> Result<()> {
    ensure!(
        std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"),
        "granted GPU window and live expert tiers required"
    );
    let root = PathBuf::from(
        std::env::var_os("D1_COMPOSITION_REFERENCE").context("composition reference missing")?,
    );
    let reference: CompositionReference =
        serde_json::from_slice(&std::fs::read(root.join("composition.json"))?)?;
    ensure!(
        reference.revision == "1017"
            && reference.shape[0] == 599
            && reference.tokens.len() == 600
            && reference.rows.len() == 599
            && reference.arms == ["R1", "R2", "R3", "R4", "R5"]
            && reference.nll_path_spread.is_finite()
            && reference.nll_path_spread > 0.0
            && reference.nll_limit == 2.0 * reference.nll_path_spread
            && reference.rows.iter().all(|r| r.top1 < reference.shape[1]
                && r.nll.len() == 5
                && r.nll.iter().all(|v| v.is_finite())
                && r.margin.is_finite()
                && r.margin >= 0.0
                && r.spread.is_finite()
                && r.spread >= 0.0),
        "Runner FAIL composition frozen reference contract"
    );
    let model = PathBuf::from(std::env::var_os("F3_MODEL").context("F3_MODEL missing")?);
    let runtime =
        PathBuf::from(std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("runtime missing")?);
    let output = PathBuf::from(
        std::env::var_os("D1_COMPOSITION_OUTPUT").context("composition output missing")?,
    );
    std::fs::create_dir(&output)?;
    let settings = crate::backend::Settings {
        tree_builder: crate::backend::TreeBuilder::Waves,
        spec_budget: crate::backend::SpecBudget::Chain,
        spec_graph: false,
        draft_model: None,
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::generate::kv::KvFormat::Bf16,
        runtime_dir: Some(runtime),
    };
    #[cfg(feature = "cuda")]
    let mut startup_window = Some(crate::backend::cuda::engine::profile::Range::new(
        true,
        c"D1_CENSUS",
    ));
    let mut engine = Engine::load(&model, 0, 640, None, settings)?;
    ensure!(
        engine.config.num_hidden_layers == 40
            && engine.deepseek_engram.is_some()
            && engine.moe_slots.is_some()
            && engine.deepseek_ffn.as_ref().is_some_and(|ffn| ffn.tiered),
        "composition engine geometry/Engram/native expert tier binding"
    );
    ensure!(
        engine.config.vocab_size == reference.shape[1],
        "composition model/reference vocabulary"
    );
    #[cfg(feature = "cuda")]
    let cold_graph = {
        ensure!(engine.graph_decode(), "D1 graphs were not bound at setup");
        engine.set_token(reference.tokens[0])?;
        let before = engine.device.ctx.mem_get_info()?.0;
        engine.decode(true, None)?;
        engine.device.ctx.synchronize()?;
        let after = engine.device.ctx.mem_get_info()?.0;
        ensure!(
            before == after,
            "Runner FAIL cold graph replay changed device allocation"
        );
        composition_live_state(&engine, 1, 1)?;
        let logits = engine.decode_logits()?;
        ensure!(
            logits.len() == reference.shape[1] && logits.iter().all(|v| v.is_finite()),
            "Runner FAIL cold graph logits"
        );
        let mut state = Vec::new();
        composition_state(&engine, 1, 1, &mut state)?;
        println!(
            "PASS COMPOSITION_GRAPH_COLD_ALLOCATION position=0 free_before_bytes={before} free_after_bytes={after} allocation_delta_bytes=0"
        );
        engine.reset()?;
        (logits, state)
    };
    #[cfg(feature = "cuda")]
    {
        ensure!(engine.graph_decode(), "D1 graphs were not bound at setup");
        composition_graph_counts(&engine)?;
        composition_capture_faults(&mut engine)?;
        let before = composition_native_state(&engine)?;
        let free = engine.device.ctx.mem_get_info()?.0;
        engine.capture()?;
        ensure!(
            composition_native_state(&engine)? == before
                && engine.device.ctx.mem_get_info()?.0 == free,
            "idempotent graph capture changed state/allocation"
        );
        println!("PASS DEEPSEEK_GRAPH_CAPTURE faults=4 state_bits=0 ready_capture_idempotent=true");
    }
    let mut score = CompositionScore::new(&root, &output.join("decode.f32"), &reference)?;
    let mut state_output =
        std::io::BufWriter::new(std::fs::File::create(output.join("decode.state"))?);
    println!("COMPOSITION_ARM singleton_decode primary=true");
    engine.prefill(&reference.tokens[..1], None)?;
    composition_live_state(&engine, 1, 1)?;
    score.row(0, &engine.decode_logits()?)?;
    composition_state(&engine, 1, 1, &mut state_output)?;
    #[cfg(feature = "cuda")]
    let cold_accepted = {
        let logits = engine.decode_logits()?;
        let logit_differences = logits
            .iter()
            .zip(&cold_graph.0)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let mut state = Vec::new();
        composition_state(&engine, 1, 1, &mut state)?;
        let state_differences = state
            .iter()
            .zip(&cold_graph.1)
            .filter(|(a, b)| a != b)
            .count()
            + state.len().abs_diff(cold_graph.1.len());
        println!(
            "{} COMPOSITION_GRAPH_COLD_IDENTITY position=0 logits_bit_mismatches={logit_differences} state_byte_mismatches={state_differences}",
            if logit_differences == 0 && state_differences == 0 {
                "PASS"
            } else {
                "DEFECT"
            }
        );
        logit_differences == 0 && state_differences == 0
    };
    #[cfg(feature = "cuda")]
    drop(cold_graph);
    for position in 1..599 {
        engine.set_token(reference.tokens[position])?;
        let range = census_range(true, position, "decode");
        engine.decode(false, None)?;
        engine.device.ctx.synchronize()?;
        drop(range);
        #[cfg(feature = "cuda")]
        if position == 1 {
            drop(startup_window.take());
        }
        composition_live_state(&engine, position + 1, 1)?;
        composition_state(&engine, position + 1, 1, &mut state_output)?;
        score.row(position, &engine.decode_logits()?)?;
    }
    std::io::Write::flush(&mut state_output)?;
    let accepted = score.finish(false)?;
    drop(score);
    engine.reset()?;
    for kv in &engine
        .state
        .compressed
        .as_ref()
        .context("composition reset state missing")?
        .kv
    {
        ensure!(
            engine.device.stream.clone_dtoh(&kv.count)? == [0]
                && engine.device.stream.clone_dtoh(&kv.cursor)? == [0],
            "composition reset retained compressed state"
        );
    }
    let mut chunk_score = CompositionScore::new(&root, &output.join("chunked.f32"), &reference)?;
    println!("COMPOSITION_ARM chunked_prefill informational=true");
    engine.prefill_chunks(&reference.tokens[..599], None, 599, |e, chunk| {
        composition_live_state(e, e.position + chunk.len(), chunk.len())?;
        for row in 0..chunk.len() {
            e.deepseek_operator(
                Operator::Head,
                0,
                Step {
                    rows: row + 1,
                    input: Input::Ids,
                    head: Head::Last,
                    mask: Mask::Causal,
                },
            )?;
            e.logits_cache.mark_valid();
            chunk_score.row(e.position + row, &e.decode_logits()?)?;
        }
        Ok(())
    })?;
    let _informational = chunk_score.finish(true)?;
    #[cfg(feature = "cuda")]
    let mut graph_accepted = true;
    #[cfg(feature = "cuda")]
    for request in 0..2 {
        use std::io::{Read, Write};
        engine.reset()?;
        engine.capture()?;
        let mut logits_reference =
            std::io::BufReader::new(std::fs::File::open(output.join("decode.f32"))?);
        let mut state_reference =
            std::io::BufReader::new(std::fs::File::open(output.join("decode.state"))?);
        let mut differences = [0usize; 2];
        let replay_free = engine.device.ctx.mem_get_info()?.0;
        for position in 0..599 {
            engine.set_token(reference.tokens[position])?;
            let range = census_range(true, position, "graph-decode");
            engine.decode(true, None)?;
            engine.device.ctx.synchronize()?;
            drop(range);
            composition_live_state(&engine, position + 1, 1)?;
            let logits = engine.decode_logits()?;
            ensure!(
                logits.len() == reference.shape[1] && logits.iter().all(|v| v.is_finite()),
                "Runner FAIL graph logits shape/finiteness"
            );
            let mut raw = Vec::with_capacity(logits.len() * 4);
            for value in logits {
                raw.write_all(&value.to_le_bytes())?;
            }
            let mut expected = vec![0; raw.len()];
            logits_reference.read_exact(&mut expected)?;
            let logit_differences = raw
                .as_chunks::<4>()
                .0
                .iter()
                .zip(expected.as_chunks::<4>().0.iter())
                .filter(|(a, b)| a != b)
                .count();
            raw.clear();
            composition_state(&engine, position + 1, 1, &mut raw)?;
            expected.resize(raw.len(), 0);
            state_reference.read_exact(&mut expected)?;
            let state_differences = raw.iter().zip(&expected).filter(|(a, b)| a != b).count();
            differences[0] += logit_differences;
            differences[1] += state_differences;
            println!(
                "COMPOSITION_GRAPH_IDENTITY request={request} position={position} logits_words={} logits_bit_mismatches={logit_differences} state_bytes={} state_byte_mismatches={state_differences}",
                reference.shape[1],
                raw.len()
            );
        }
        let free_after = engine.device.ctx.mem_get_info()?.0;
        ensure!(
            free_after == replay_free,
            "Runner FAIL graph replay changed device allocation"
        );
        println!(
            "PASS COMPOSITION_GRAPH_ALLOCATION request={request} free_before_bytes={replay_free} free_after_bytes={free_after} allocation_delta_bytes=0"
        );
        let mut extra = [0u8];
        ensure!(
            logits_reference.read(&mut extra)? == 0 && state_reference.read(&mut extra)? == 0,
            "Runner FAIL graph reference trailing data"
        );
        println!(
            "{} COMPOSITION_GRAPH_IDENTITY request={request} rows=599 logits_bit_mismatches={} state_byte_mismatches={} resets=true",
            if differences == [0, 0] {
                "PASS"
            } else {
                "DEFECT"
            },
            differences[0],
            differences[1]
        );
        graph_accepted &= differences == [0, 0];
    }
    #[cfg(feature = "cuda")]
    ensure!(
        graph_accepted && cold_accepted,
        "DEFECT graph/eager identity"
    );
    ensure!(accepted, "DEFECT full-model composition");
    Ok(())
}

#[test]
#[ignore = "requires a GPU"]
fn engram_mask_tracks_changed_spans_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    let mut mask = EngramMask::new(s, 17)?;
    mask.update(s, 17, None)?;
    mask.update(s, 17, None)?;
    assert_eq!(s.clone_dtoh(&mask.device)?, [1; 17]);
    let mut mixed = [true; 17];
    mixed[3] = false;
    mixed[13] = false;
    mask.update(s, 17, Some(&mixed))?;
    assert_eq!(s.clone_dtoh(&mask.device)?, mixed.map(u8::from));
    mask.update(s, 4, None)?;
    let mut expected = [1; 17];
    expected[13] = 0;
    assert_eq!(s.clone_dtoh(&mask.device)?, expected);
    mask.update(s, 17, None)?;
    assert_eq!(s.clone_dtoh(&mask.device)?, [1; 17]);
    assert!(mask.update(s, 17, Some(&[false])).is_err());
    mask.update(s, 4, None)?;
    mask.known = 0;
    mask.update(s, 17, Some(&[false; 17]))?;
    assert_eq!(s.clone_dtoh(&mask.device)?, [0; 17]);
    Ok(())
}

/// Golden-ratio stride: the phase sequence never repeats (the mhc gate idiom).
/// FP32-vs-FP64 accumulation over at most 2*mult terms of magnitude <= 2.
const OUTPUT_ABS_TOL: f64 = 1e-6;
const PRE_ABS_TOL: f64 = 1e-5;
const POST_ABS_TOL: f64 = 1e-5;
const COMB_ABS_TOL: f64 = 1e-4;
const OUTPUT_ULP_TOL: u32 = 1;

use crate::test_support::mhc::pattern_075 as pattern;

use crate::test_support::mhc::MhcOracle as Oracle;

trait OracleUpdate {
    fn update(&self, sublayer: &[bf16], residual: &[bf16], post: &[f64], comb: &[f64])
    -> Vec<bf16>;
}

impl OracleUpdate for Oracle {
    fn update(
        &self,
        sublayer: &[bf16],
        residual: &[bf16],
        post: &[f64],
        comb: &[f64],
    ) -> Vec<bf16> {
        let mut out = vec![bf16::ZERO; self.mult * self.hidden];
        for j in 0..self.mult {
            for h in 0..self.hidden {
                let mut acc = post[j] * f64::from(sublayer[h].to_f32());
                for k in 0..self.mult {
                    // model.py Block.hc_post: the stored row index selects the residual
                    // copy, so out[j] sums comb[k,j]*residual[k].
                    acc +=
                        comb[k * self.mult + j] * f64::from(residual[k * self.hidden + h].to_f32());
                }
                out[j * self.hidden + h] = bf16::from_f32(acc as f32);
            }
        }
        out
    }
}

struct HcFixture {
    fn_w: Vec<f32>,
    base: Vec<f32>,
    scale: Vec<f32>,
    out: Vec<bf16>,
}

fn fixture(seed: usize, mult: usize, hidden: usize, rows: usize) -> HcFixture {
    let mix = (2 + mult) * mult;
    let fn_w: Vec<f32> = (0..mix * mult * hidden)
        .map(|i| (pattern(seed * 31 + i, 1.7) * 0.1) as f32)
        .collect();
    let base: Vec<f32> = (0..mix)
        .map(|i| (pattern(seed * 17 + i, 2.3) * 0.5) as f32)
        .collect();
    let scale: Vec<f32> = vec![0.5, 0.75, 1.25];
    let out: Vec<bf16> = (0..rows * hidden)
        .map(|i| bf16::from_f32(pattern(seed * 13 + i, 3.9) as f32))
        .collect();
    HcFixture {
        fn_w,
        base,
        scale,
        out,
    }
}

fn upload_f32(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn uploaded_sublayer(
    fx: &HcFixture,
    upload: &Arc<crate::backend::gpu::CudaStream>,
) -> Result<HcSublayerWeights> {
    Ok(HcSublayerWeights {
        fn_w: testing::upload(upload, upload_f32(&fx.fn_w))?,
        base: testing::upload(upload, upload_f32(&fx.base))?,
        scale: testing::upload(upload, upload_f32(&fx.scale))?,
    })
}

#[test]
fn deepseek_hc_binding_pins_the_shared_runtime_semantics() {
    let root: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../../tests/data/deepseek41-flash-config.json"
    ))
    .unwrap();
    let spec = crate::model_spec::ModelSpec::deepseek_v41(&root, &serde_json::Value::Null).unwrap();
    let binding = deepseek_hc_binding(&spec).unwrap();
    assert_eq!(
        binding.policy,
        hc_pre_policy(Architecture::DeepseekV41).unwrap()
    );
    assert_eq!(binding.rounding, HcRounding::Fp32);
    assert_eq!(binding.orientation, HcCombOrientation::Transposed);
    assert_eq!(binding.fn_dtype, HcFnDtype::F32);
    assert_eq!(
        binding.params,
        HcParams {
            mult: 4,
            hidden: 5120,
            iters: 20,
            eps: 1e-6,
            norm_eps: 1e-20,
        }
    );
}

mod layers;

mod oracle;

mod layer0;
use oracle::*;

#[cfg(feature = "cuda")]
#[derive(serde::Deserialize)]
struct SourceCell {
    owner: usize,
    position: usize,
    name: String,
    #[serde(default)]
    kind: String,
    input: Vec<u16>,
    #[serde(alias = "width")]
    k: usize,
    #[serde(default)]
    n: usize,
    output: Vec<f32>,
    #[serde(default)]
    epsilon: f32,
    spread: f64,
    analytic: f64,
    bound: f64,
    #[serde(default)]
    act_codes: Vec<u8>,
    #[serde(default)]
    act_scales: Vec<u8>,
}

#[cfg(feature = "cuda")]
#[derive(serde::Deserialize)]
struct SourceRotary {
    owner: usize,
    position: usize,
    kind: String,
    heads: usize,
    width: usize,
    input: Vec<u16>,
    output: Vec<u16>,
    rotary: Vec<f32>,
    spread: f64,
    analytic: f64,
    bound: f64,
}

#[cfg(feature = "cuda")]
struct SourceOps {
    device: Device,
    blas: Blas,
    common: CommonOpsRef,
    latent: LatentWindowAttention,
    weights: std::collections::BTreeMap<String, Vec<u8>>,
}

#[cfg(feature = "cuda")]
impl SourceOps {
    fn reduction_proof(&self, cell: &SourceCell, column: usize, got: f32) -> Result<bool> {
        if cell.kind.is_empty() {
            return Ok(false);
        }
        let weight = self.weight(cell, "weight")?;
        let mut exact = 0.0f64;
        let mut absolute = 0.0f64;
        for i in 0..cell.k {
            let (a, b) = if cell.kind == "fp8" {
                ensure!(
                    cell.act_codes.len() == cell.k && cell.act_scales.len() == cell.k / 32,
                    "source FP8 recorded activation shape"
                );
                let scales = self.weight(cell, "scale")?;
                let a = f64::from(crate::numerics::fp8::decode_e4m3(cell.act_codes[i]))
                    * 2.0f64.powi(i32::from(cell.act_scales[i / 32]) - 127);
                let b = f64::from(crate::numerics::fp8::decode_e4m3(
                    weight[column * cell.k + i],
                )) * 2.0f64
                    .powi(i32::from(scales[column / 32 * (cell.k / 32) + i / 32]) - 127);
                (a, b)
            } else {
                let offset = (column * cell.k + i) * 2;
                (
                    f64::from(bf16::from_bits(cell.input[i]).to_f32()),
                    f64::from(
                        bf16::from_bits(u16::from_le_bytes([weight[offset], weight[offset + 1]]))
                            .to_f32(),
                    ),
                )
            };
            exact += a * b;
            absolute += (a * b).abs();
        }
        let gamma = cell.k as f64 * 2.0f64.powi(-24) / (1.0 - cell.k as f64 * 2.0f64.powi(-24));
        let radius = gamma * absolute;
        let store = |x: f64| {
            if cell.kind == "f32_output" {
                f64::from(x as f32)
            } else {
                f64::from(bf16::from_f64(x).to_f32())
            }
        };
        let interval = [store(exact - radius), store(exact + radius)];
        let want = cell.output[column];
        let proven = [got, want]
            .iter()
            .all(|&v| interval[0] <= f64::from(v) && f64::from(v) <= interval[1]);
        println!(
            "SOURCE_STORE_PROOF owner={} position={} op={} column={column} n={} exact={exact:e} sum_abs={absolute:e} gamma={gamma:e} interval={interval:?} candidate={got:e} publisher={want:e} exempt={proven}",
            cell.owner, cell.position, cell.name, cell.k
        );
        Ok(proven)
    }

    fn weight(&self, cell: &SourceCell, suffix: &str) -> Result<&[u8]> {
        self.weights
            .get(&format!("{}.{suffix}", cell.name))
            .map(Vec::as_slice)
            .context("source operator weight absent")
    }

    fn execute(
        &self,
        cell: &SourceCell,
        rows: usize,
        graph: bool,
        control: bool,
    ) -> Result<Vec<f32>> {
        use crate::backend::cuda::ops::linear::{Bf16F32Plan, Fp8ScaleRef, LinearWeightRef};
        let s = &self.device.stream;
        let (k, n) = (cell.k, if cell.n == 0 { cell.k } else { cell.n });
        let mut input: Vec<_> = cell.input.iter().copied().map(bf16::from_bits).collect();
        if control {
            input.rotate_left(1);
        }
        let x = s.clone_htod(&input.repeat(rows))?;
        let xv = view(&x, s, 0, [rows as u32, k as u32], [k as u64, 1])?;
        let mut y = s.clone_htod(&vec![bf16::from_f32(127.0); rows * n + 16])?;
        let mut yf = s.clone_htod(&vec![127.0f32; rows * n + 16])?;
        let mut yv = TensorMut(view(&y, s, 0, [rows as u32, n as u32], [n as u64, 1])?);
        let raw = self.weight(cell, "weight")?;
        let w = s.clone_htod(raw)?;
        let weight_pointer = w.device_ptr(s).0;
        let wv = unsafe {
            Tensor::<bf16, 2>::new(
                weight_pointer,
                [n as u32, k as u32],
                [k as u64, 1],
                w.len() as u64,
            )
        };
        let float_plan = if cell.kind == "f32_output" {
            Some(Bf16F32Plan::new(
                &self.device.ctx,
                xv,
                wv?,
                view(&yf, s, 0, [rows as u32, n as u32], [n as u64, 1])?,
            )?)
        } else {
            None
        };
        let codes = s.alloc_zeros::<u8>(rows * k)?;
        let scales = s.alloc_zeros::<u8>(rows * k / 32)?;
        let mut cv = TensorMut(view(&codes, s, 0, [rows as u32, k as u32], [k as u64, 1])?);
        let mut sv = TensorMut(view(
            &scales,
            s,
            0,
            [rows as u32, (k / 32) as u32],
            [(k / 32) as u64, 1],
        )?);
        let ws = if cell.kind == "fp8" {
            Some(s.clone_htod(self.weight(cell, "scale")?)?)
        } else {
            None
        };
        let fp8 = if let Some(ws) = &ws {
            Some(self.blas.fp8_ops()?.bind_block(
                LinearWeightRef::Fp8 {
                    codes: view(&w, s, 0, [n as u32, k as u32], [k as u64, 1])?,
                    scale: Fp8ScaleRef::E8m0(view(
                        ws,
                        s,
                        0,
                        [n.div_ceil(32) as u32, (k / 32) as u32],
                        [(k / 32) as u64, 1],
                    )?),
                    layout: crate::numerics::fp8::Fp8ScaleLayout::Block(
                        crate::numerics::fp8::Fp8BlockScale::new(
                            [32, 32],
                            safetensors::Dtype::F8_E8M0,
                        )?,
                    ),
                },
                cv.0,
                Fp8ScaleRef::E8m0(sv.0),
                &yv,
            )?)
        } else {
            None
        };
        if cell.kind == "bf16" {
            self.blas
                .prepare_skinny(crate::backend::setup::LinearShape {
                    rows,
                    output: n,
                    input: k,
                })?;
        }
        let end = i32::try_from(cell.position + rows)?;
        let meta = s.clone_htod(&[cell.position as i32, rows as i32, end, end, 1, 0, 0, 0])?;
        let seq = SeqRef {
            ptr: meta.device_ptr(s).0,
        };
        let mut launch = || -> Result<()> {
            if let Some(plan) = &float_plan {
                return plan.run(s);
            }
            if let Some(plan) = &fp8 {
                self.latent.act_quant(s, xv, &mut cv, &mut sv)?;
                return plan.run(s);
            }
            if cell.kind == "bf16" {
                return self.blas.linear_typed_bound(
                    crate::plan::op_contract::ExecutionPhase::Prefill,
                    LinearWeightRef::Bf16(unsafe {
                        Tensor::new(
                            weight_pointer,
                            [n as u32, k as u32],
                            [k as u64, 1],
                            w.len() as u64,
                        )?
                    }),
                    xv,
                    &mut yv,
                    16,
                );
            }
            ensure!(
                cell.kind.is_empty() && cell.epsilon > 0.0,
                "source norm contract"
            );
            self.common.norm.rms_with(
                s,
                RowDomain {
                    meta: seq,
                    row_base: 0,
                    row_capacity: rows as u32,
                },
                unsafe {
                    Tensor::new(
                        xv.ptr,
                        [rows as u32, 1, k as u32],
                        [k as u64, k as u64, 1],
                        xv.span_bytes,
                    )?
                },
                unsafe { Tensor::new(weight_pointer, [k as u32], [1], w.len() as u64)? },
                &mut TensorMut(unsafe {
                    Tensor::new(
                        yv.0.ptr,
                        [rows as u32, 1, k as u32],
                        [k as u64, k as u64, 1],
                        yv.0.span_bytes,
                    )?
                }),
                RmsOptions {
                    mode: RmsMode::Unrounded,
                    eps: cell.epsilon,
                },
            )
        };
        launch()?;
        if fp8.is_some() && !control {
            ensure!(
                s.clone_dtoh(&codes)? == cell.act_codes.repeat(rows)
                    && s.clone_dtoh(&scales)? == cell.act_scales.repeat(rows),
                "source activation codec DEFECT {}",
                cell.name
            );
        }
        if graph {
            self.device.ctx.synchronize()?;
            s.memcpy_htod(&vec![bf16::from_f32(127.0); rows * n + 16], &mut y)?;
            s.memcpy_htod(&vec![127.0f32; rows * n + 16], &mut yf)?;
            crate::backend::cuda::moe::testing::capture(s, || {
                launch()?;
                Ok(())
            })?
            .launch()?;
        }
        let out = if float_plan.is_some() {
            s.clone_dtoh(&yf)?
        } else {
            s.clone_dtoh(&y)?.into_iter().map(bf16::to_f32).collect()
        };
        ensure!(
            out.iter().all(|v| v.is_finite()) && out[rows * n..].iter().all(|&v| v == 127.0),
            "source operator finite/guard"
        );
        Ok(out[..rows * n].to_vec())
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA device, FF_DS41_GPU_WINDOW=granted, F3_MODEL, FLYINGFISH_RUNTIME_DIR and D1_SOURCE_REFERENCE"]
fn deepseek_compressor_indexer_sources_gpu() -> Result<()> {
    ensure!(
        std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window required"
    );
    #[derive(serde::Deserialize)]
    struct Fixture {
        reference_only: bool,
        candidate_seen: bool,
        projections: Vec<SourceCell>,
        norms: Vec<SourceCell>,
        rotaries: Vec<SourceRotary>,
    }
    let fixture: Fixture =
        serde_json::from_slice(&std::fs::read(std::env::var("D1_SOURCE_REFERENCE")?)?)?;
    ensure!(
        fixture.reference_only
            && !fixture.candidate_seen
            && fixture.projections.len() == 81
            && fixture.norms.len() == 16,
        "source reference scope"
    );
    let mapped = crate::format::checkpoint::MappedCheckpoint::open(&PathBuf::from(std::env::var(
        "F3_MODEL",
    )?))?;
    mapped.typed_headers()?;
    let mut weights = std::collections::BTreeMap::new();
    for cell in fixture.projections.iter().chain(&fixture.norms) {
        for suffix in if cell.kind == "fp8" {
            &['w', 's'][..]
        } else {
            &['w'][..]
        } {
            let name = format!(
                "{}.{}",
                cell.name,
                if *suffix == 'w' { "weight" } else { "scale" }
            );
            if weights.contains_key(&name) {
                continue;
            }
            let shard = mapped
                .index
                .weight_map
                .get(&name)
                .with_context(|| format!("source weight {name} missing"))?;
            let tensor = mapped.tensor_in_shard(shard, &name)?;
            let mut data = vec![0u8; tensor.data().len()];
            mapped.read_mapped_range(shard, tensor.data(), &mut data)?;
            let dtype = if *suffix == 's' {
                safetensors::Dtype::F8_E8M0
            } else if cell.kind == "fp8" {
                safetensors::Dtype::F8_E4M3
            } else {
                safetensors::Dtype::BF16
            };
            ensure!(tensor.dtype() == dtype, "source weight native dtype {name}");
            let shape = if *suffix == 's' {
                vec![cell.n.div_ceil(32), cell.k / 32]
            } else if cell.n == 0 {
                vec![cell.k]
            } else {
                vec![cell.n, cell.k]
            };
            ensure!(tensor.shape() == shape, "source weight native shape {name}");
            weights.insert(name, data);
        }
    }
    let device = Device::new(0)?;
    let ops = Ops::new_with_swiglu_rounding(&device.ctx, crate::model_spec::SwigluRounding::Twice)?;
    #[cfg(feature = "cuda")]
    let closure = Rc::new(crate::backend::cuda::engine::closure::Closure::new(
        false,
        "source operator gate".into(),
    ));
    #[cfg(feature = "cuda")]
    let mut blas = Blas::new(
        &device,
        &ops,
        &PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?),
        closure,
    )?;
    #[cfg(feature = "rocm")]
    let mut blas = Blas::new(device.stream.clone())?;
    blas.enable_fp8(&device.ctx)?;
    let runtime = SourceOps {
        common: CommonOpsRef::new(&device.ctx)?,
        latent: LatentWindowAttention::new(&device.ctx)?,
        device,
        blas,
        weights,
    };
    let (mut defects, mut cases, mut controls) = (0usize, 0usize, 0usize);
    for cell in fixture.projections.iter().chain(&fixture.norms) {
        ensure!(
            cell.bound.is_finite()
                && cell.bound >= 0.0
                && cell.bound == (3.0 * cell.spread).max(cell.analytic)
                && cell.input.len() == cell.k,
            "source frozen band/input"
        );
        let width = cell.output.len();
        ensure!(
            width == if cell.n == 0 { cell.k } else { cell.n },
            "source output shape"
        );
        for rows in [1usize, 5, 16] {
            let eager = runtime.execute(cell, rows, false, false)?;
            let graph = runtime.execute(cell, rows, true, false)?;
            let repeat_bits = eager
                .iter()
                .zip(&graph)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let tiled: Vec<f32> = (0..eager.len()).map(|i| cell.output[i % width]).collect();
            let (max, _) = crate::numerics::verify::max_abs_rmse(
                &format!("deepseek.source.{}.p{}", cell.name, cell.position),
                &eager,
                &tiled,
            )?;
            let (mut bad, mut exempt) = (0usize, 0usize);
            for (i, &value) in eager.iter().enumerate() {
                if (f64::from(value) - f64::from(cell.output[i % width])).abs() > cell.bound {
                    if runtime.reduction_proof(cell, i % width, value)? {
                        exempt += 1;
                    } else {
                        bad += 1;
                    }
                }
            }
            defects += bad + repeat_bits;
            cases += 1;
            println!(
                "SOURCE_OWNER owner={} position={} op={} rows={rows} defects={bad} exempt={exempt} repeat_bits={repeat_bits} max={max:e} bound={:e}",
                cell.owner, cell.position, cell.name, cell.bound
            );
        }
        let control = runtime.execute(cell, 1, false, true)?;
        ensure!(
            control
                .iter()
                .zip(&cell.output)
                .any(|(&a, &b)| (f64::from(a) - f64::from(b)).abs() > cell.bound),
            "source shifted-input control escaped {}",
            cell.name
        );
        controls += 1;
    }
    defects += source_rotary_cases(&runtime.device, &ops, &fixture.rotaries)?;
    println!(
        "{} SOURCE_OPERATORS cases={cases} defects={defects} shifted_input_controls={controls}",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(
        defects == 0 && cases == 291 && controls == 97,
        "source operators DEFECT"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn source_rotary_cases(device: &Device, ops: &Ops, cells: &[SourceRotary]) -> Result<usize> {
    ensure!(cells.len() == 48, "source rotary reference coverage");
    let s = &device.stream;
    let mut defects = 0;
    for cell in cells {
        let count = cell.heads * cell.width;
        ensure!(
            cell.input.len() == count
                && cell.output.len() == count
                && cell.rotary.len() == 64
                && cell.bound.is_finite()
                && cell.bound == (3.0 * cell.spread).max(cell.analytic),
            "source rotary reference shape/band"
        );
        let want: Vec<_> = cell.output.iter().copied().map(bf16::from_bits).collect();
        for rows in [1usize, 5, 16] {
            let original: Vec<_> = cell
                .input
                .repeat(rows)
                .into_iter()
                .map(bf16::from_bits)
                .collect();
            let mut x = s.clone_htod(&original)?;
            let rotations = s.clone_htod(&cell.rotary.repeat(rows))?;
            let tv = view(&rotations, s, 0, [rows as u32, 64], [64, 1])?;
            let mut xv = TensorMut(view(
                &x,
                s,
                0,
                [rows as u32, cell.heads as u32, cell.width as u32],
                [count as u64, cell.width as u64, 1],
            )?);
            ops.rope_pair_tail(s, &mut xv, tv)?;
            let eager = s.clone_dtoh(&x)?;
            s.memcpy_htod(&original, &mut x)?;
            let graph = crate::backend::cuda::moe::testing::capture(s, || {
                ops.rope_pair_tail(s, &mut xv, tv)?;
                Ok(())
            })?;
            graph.launch()?;
            let got = s.clone_dtoh(&x)?;
            ensure!(
                want.iter().all(|v| v.is_finite())
                    && eager.iter().all(|v| v.is_finite())
                    && got.iter().all(|v| v.is_finite()),
                "source rotary non-finite value owner={} position={} kind={}",
                cell.owner,
                cell.position,
                cell.kind
            );
            let repeat = eager
                .iter()
                .zip(&got)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let bad = got
                .iter()
                .enumerate()
                .filter(|(i, v)| bf16_exceeds_bound(**v, want[i % count], cell.bound))
                .count();
            let untouched = got
                .iter()
                .enumerate()
                .filter(|(i, v)| {
                    i % cell.width < cell.width - 64 && v.to_bits() != original[*i].to_bits()
                })
                .count();
            defects += repeat + bad + untouched;
            println!(
                "SOURCE_ROTARY owner={} position={} kind={} rows={rows} beyond={bad} repeat_bits={repeat} untouched_bits={untouched} bound={:e}",
                cell.owner, cell.position, cell.kind, cell.bound
            );
            if rows == 1 && cell.position != 0 {
                let mut wrong = cell.rotary.clone();
                for pair in wrong.as_chunks_mut::<2>().0 {
                    pair[1] = -pair[1];
                }
                let wrong = s.clone_htod(&wrong)?;
                s.memcpy_htod(&original, &mut x)?;
                ops.rope_pair_tail(s, &mut xv, view(&wrong, s, 0, [1, 64], [64, 1])?)?;
                let mutant = s.clone_dtoh(&x)?;
                ensure!(
                    mutant.iter().zip(&want).any(|(a, b)| (f64::from(a.to_f32())
                        - f64::from(b.to_f32()))
                    .abs()
                        > cell.bound),
                    "source rotary inverse control escaped"
                );
            }
        }
    }
    println!(
        "{} SOURCE_ROTARY cells={} executions={} defects={defects}",
        if defects == 0 { "PASS" } else { "DEFECT" },
        cells.len(),
        cells.len() * 3
    );
    Ok(defects)
}

#[cfg(feature = "cuda")]
#[derive(serde::Deserialize)]
struct EngramCell {
    key: String,
    layer: usize,
    position: usize,
    ids: Vec<u32>,
    text_mask: Vec<bool>,
    hashes: Vec<u64>,
    input: Vec<i16>,
    output: Vec<i16>,
    projection: Vec<i16>,
}

#[cfg(feature = "cuda")]
#[derive(serde::Deserialize)]
struct EngramBand {
    key: String,
    spread: f64,
    analytic: f64,
    bound: f64,
}

fn bf16_exceeds_bound(actual: bf16, expected: bf16, bound: f64) -> bool {
    let a = f64::from(actual.to_f32());
    let b = f64::from(expected.to_f32());
    !(a.is_finite() && b.is_finite() && bound.is_finite() && (a - b).abs() <= bound)
}

#[test]
fn deepseek_bf16_bound_rejects_non_finite_values() {
    let one = bf16::from_f32(1.0);
    assert!(!bf16_exceeds_bound(one, one, 0.0));
    assert!(bf16_exceeds_bound(bf16::NAN, one, 1.0));
    assert!(bf16_exceeds_bound(one, bf16::NAN, 1.0));
    assert!(bf16_exceeds_bound(bf16::INFINITY, one, 1.0));
    assert!(bf16_exceeds_bound(one, bf16::NEG_INFINITY, 1.0));
    assert!(bf16_exceeds_bound(one, one, f64::NAN));
}

#[cfg(feature = "cuda")]
fn engram_distance(actual: &[bf16], expected: &[bf16], bound: f64) -> Result<(usize, f64)> {
    let (maximum, _) = crate::numerics::verify::max_abs_rmse("deepseek.engram", actual, expected)?;
    let beyond = actual
        .iter()
        .zip(expected)
        .filter(|&(a, b)| bf16_exceeds_bound(*a, *b, bound))
        .count();
    Ok((beyond, maximum))
}

#[cfg(feature = "cuda")]
#[derive(serde::Deserialize)]
struct EngramOperands {
    key: String,
    codes: Vec<u8>,
    scales: Vec<u8>,
}

#[cfg(feature = "cuda")]
fn engram_projection_proof(
    s: &Arc<CudaStream>,
    runtime: &DeepseekEngram,
    cell: &EngramCell,
    operands: &EngramOperands,
) -> Result<usize> {
    let k = runtime.width * crate::models::engram::ENGRAM_HEAD_DIM;
    let codes = s.clone_dtoh(&runtime.codes.slice(..k))?;
    let scales = s.clone_dtoh(&runtime.scales.slice(..k / 32))?;
    ensure!(
        operands.codes.len() == k && operands.scales.len() == k / 32,
        "Engram operand extent"
    );
    let different = codes
        .iter()
        .zip(&operands.codes)
        .filter(|(a, b)| a != b)
        .count()
        + scales
            .iter()
            .zip(&operands.scales)
            .filter(|(a, b)| a != b)
            .count();
    if different > 0 {
        println!(
            "DEFECT ENGRAM_PREPARE key={} operand_bits={different}",
            cell.key
        );
        return Ok(different);
    }
    let weights = &runtime
        .layers
        .iter()
        .find(|v| v.id == cell.layer)
        .and_then(|v| v.weights.as_ref())
        .context("Engram projection weights")?
        .projection;
    let actual = s.clone_dtoh(&runtime.projection.slice(..cell.projection.len()))?;
    let eps = f64::from(f32::EPSILON) * 0.5;
    let operations = k as f64;
    let gamma = operations * eps / (1.0 - operations * eps);
    let mut defects = 0;
    let mut exemptions = 0;
    for (row, (&a, &bits)) in actual.iter().zip(&cell.projection).enumerate() {
        let b = bf16::from_bits(bits as u16);
        if a.to_bits() == b.to_bits() {
            continue;
        }
        let wc = s.clone_dtoh(&weights.codes.slice(row * k..(row + 1) * k))?;
        let ws = s.clone_dtoh(
            &weights
                .scale
                .slice((row / 32) * (k / 32)..(row / 32 + 1) * (k / 32)),
        )?;
        let mut sum = 0.0f64;
        let mut absolute = 0.0f64;
        for i in 0..k {
            let term = f64::from(crate::numerics::fp8::decode_e4m3(codes[i]))
                * mix_e8m0(scales[i / 32])
                * f64::from(crate::numerics::fp8::decode_e4m3(wc[i]))
                * mix_e8m0(ws[i / 32]);
            sum += term;
            absolute += term.abs();
        }
        let bound = (gamma + operations * f64::EPSILON) * absolute;
        let low = f64::from(bf16::from_f64(sum - bound).to_f32());
        let high = f64::from(bf16::from_f64(sum + bound).to_f32());
        let candidate = f64::from(a.to_f32());
        let publisher = f64::from(b.to_f32());
        let exempt = low <= candidate && candidate <= high && low <= publisher && publisher <= high;
        defects += usize::from(!exempt);
        exemptions += usize::from(exempt);
        println!(
            "ENGRAM_PROJECTION_PROOF key={} column={row} n={k} gamma={gamma:e} sum_abs={absolute:e} exact={sum:e} radius={bound:e} bf16_interval=[{low:e},{high:e}] candidate={candidate:e} publisher={publisher:e} exempt={exempt}",
            cell.key
        );
    }
    println!(
        "ENGRAM_PROJECTION key={} operand_bits=0 exempt={exemptions} defects={defects}",
        cell.key
    );
    Ok(defects)
}

#[cfg(feature = "cuda")]
fn engram_store_proof(
    s: &Arc<CudaStream>,
    runtime: &DeepseekEngram,
    cell: &EngramCell,
    actual: &[bf16],
    expected: &[bf16],
    bound: f64,
    norm_eps: f32,
) -> Result<usize> {
    let projection = s.clone_dtoh(&runtime.projection.slice(..cell.projection.len()))?;
    let projection_bits = projection
        .iter()
        .zip(&cell.projection)
        .filter(|(a, b)| a.to_bits() != **b as u16)
        .count();
    println!(
        "ENGRAM_ISOLATION key={} projection_bits={projection_bits}",
        cell.key
    );
    if projection_bits != 0 {
        return Ok(0);
    }
    let weights = runtime
        .layers
        .iter()
        .find(|v| v.id == cell.layer)
        .and_then(|v| v.weights.as_ref())
        .context("Engram proof weights")?;
    let q = s.clone_dtoh(&weights.q)?;
    let k = s.clone_dtoh(&weights.k)?;
    let gates = s.clone_dtoh(&runtime.gates.slice(..runtime.copies))?;
    let width = runtime.hidden;
    let eps = f64::from(f32::EPSILON) / 2.0;
    // 2026-10-29: post-candidate rule B includes cancellation stores inside the FP32 reduction interval.
    let n = width as f64;
    let gamma = n * eps / (1.0 - n * eps);
    let mut intervals = Vec::new();
    for (copy, &observed_gate) in gates.iter().enumerate() {
        let (mut h2, mut k2, mut dot, mut absolute) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for d in 0..width {
            let i = copy * width + d;
            let h = f64::from(bf16::from_bits(cell.input[i] as u16).to_f32());
            let key = f64::from(projection[i].to_f32());
            let term = h * f64::from(q[i].to_f32()) * f64::from(k[i].to_f32()) * key;
            h2 += h * h;
            k2 += key * key;
            dot += term;
            absolute += term.abs();
        }
        let norm = |sum: f64, delta: f64| {
            (sum * (1.0 + delta) / (width as f64) + f64::from(norm_eps)).sqrt()
        };
        let denominators = [
            norm(h2, -gamma) * norm(k2, -gamma),
            norm(h2, gamma) * norm(k2, gamma),
        ];
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for numerator in [dot - gamma * absolute, dot + gamma * absolute] {
            for denominator in denominators {
                let value = numerator / denominator / (width as f64).sqrt();
                lo = lo.min(value);
                hi = hi.max(value);
            }
        }
        let sigmoid = |v: f64| 1.0 / (1.0 + (-v.abs().max(1e-6).sqrt().copysign(v)).exp());
        let low = sigmoid(lo);
        let high = sigmoid(hi);
        if !(f64::from(observed_gate) >= low && f64::from(observed_gate) <= high) {
            println!(
                "DEFECT Engram gate arithmetic outside reduction bound key={} copy={copy} actual={observed_gate:e} range=[{low:e},{high:e}]",
                cell.key
            );
            return Ok(0);
        }
        let exact_dot = dot
            / ((h2 / (width as f64) + f64::from(norm_eps)).sqrt()
                * (k2 / (width as f64) + f64::from(norm_eps)).sqrt())
            / (width as f64).sqrt();
        let exact_gate = sigmoid(exact_dot);
        println!(
            "ENGRAM_GATE_PROOF key={} copy={copy} n={width} gamma={gamma:e} dot_sum_abs={absolute:e} dot_exact={dot:e} gate_exact={exact_gate:e} gate_interval=[{low:e},{high:e}]",
            cell.key
        );
        intervals.push((low, high, exact_gate));
    }
    let mut exempt = 0;
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        if (f64::from(a.to_f32()) - f64::from(b.to_f32())).abs() <= bound {
            continue;
        }
        let copy = i / width;
        let d = i % width;
        let h = f64::from(bf16::from_bits(cell.input[i] as u16).to_f32());
        let value = f64::from(projection[runtime.copies * width + d].to_f32());
        let (glo, ghi, exact_gate) = intervals[copy];
        let endpoints = [h + glo * value, h + ghi * value];
        let rounding = 2.0 * eps / (1.0 - 2.0 * eps) * (h.abs() + ghi * value.abs());
        let exact = h + exact_gate * value;
        let radius = (exact - endpoints[0])
            .abs()
            .max((exact - endpoints[1]).abs())
            + rounding;
        let low = f64::from(bf16::from_f64(exact - radius).to_f32());
        let high = f64::from(bf16::from_f64(exact + radius).to_f32());
        let candidate = f64::from(a.to_f32());
        let publisher = f64::from(b.to_f32());
        let proven = low <= candidate && candidate <= high && low <= publisher && publisher <= high;
        exempt += usize::from(proven);
        println!(
            "ENGRAM_STORE_PROOF key={} element={i} n={width} gamma={gamma:e} exact={exact:e} propagated_radius={radius:e} bf16_interval=[{low:e},{high:e}] candidate={candidate:e} publisher={publisher:e} exempt={proven}",
            cell.key
        );
    }
    Ok(exempt)
}

#[cfg(feature = "cuda")]
fn engram_gate_case(
    device: &Device,
    runtime: &mut DeepseekEngram,
    hc: &mut HcRuntime,
    state: &mut crate::backend::cuda::engine::mixer_state::StateStore,
    cell: &EngramCell,
    bound: f64,
    operands: &EngramOperands,
) -> Result<(usize, [usize; 3])> {
    let s = &device.stream;
    let input: Vec<_> = cell
        .input
        .iter()
        .map(|&v| bf16::from_bits(v as u16))
        .collect();
    let expected: Vec<_> = cell
        .output
        .iter()
        .map(|&v| bf16::from_bits(v as u16))
        .collect();
    ensure!(
        input.len() == runtime.copies * runtime.hidden
            && expected.len() == input.len()
            && cell.ids.len() == cell.text_mask.len()
            && cell.position < cell.ids.len(),
        "Engram fixture extent"
    );
    runtime.service.reset();
    for start in (0..cell.position).step_by(runtime.rows) {
        let end = (start + runtime.rows).min(cell.position);
        runtime.prepare(
            s,
            &cell.ids[start..end],
            start,
            Some(&cell.text_mask[start..end]),
        )?;
    }
    let p = cell.position;
    runtime.prepare(s, &cell.ids[p..p + 1], p, Some(&cell.text_mask[p..p + 1]))?;
    let (ticket, _) = runtime.service.prepare(
        &cell.ids[p..p + 1],
        p as u32,
        Some(&cell.text_mask[p..p + 1]),
    )?;
    ensure!(
        ticket.take(cell.layer as u32)?.hashes == cell.hashes,
        "Engram publisher hash IDs differ"
    );
    let index = runtime
        .layers
        .iter()
        .position(|v| v.id == cell.layer)
        .context("Engram fixture layer")?;
    let record_size = runtime.width * crate::models::engram::ENGRAM_NATIVE_ROW_BYTES;
    let records = s.clone_dtoh(&runtime.layers[index].records.slice(..record_size))?;
    let mut defects = 0;
    for rows in [1, 5] {
        state.set_sequence(s, p as u32, rows as u32, runtime.rows as u32)?;
        s.memcpy_htod(
            &records.repeat(rows),
            &mut runtime.layers[index]
                .records
                .slice_mut(..record_size * rows),
        )?;
        runtime
            .mask
            .update(s, rows, Some(&vec![cell.text_mask[p]; rows]))?;
        for graph in [false, true] {
            s.memcpy_htod(
                &input.repeat(rows),
                &mut hc.stream.slice_mut(..input.len() * rows),
            )?;
            if graph {
                s.synchronize()?;
                crate::backend::cuda::moe::testing::capture(s, || {
                    runtime.run(s, cell.layer, rows, hc)
                })?
                .launch()?;
            } else {
                runtime.run(s, cell.layer, rows, hc)?;
            }
            let actual = s.clone_dtoh(&hc.stream.slice(..input.len() * rows))?;
            ensure!(
                actual
                    .chunks_exact(input.len())
                    .all(|row| row == &actual[..input.len()]),
                "Engram identical rows differ within one call"
            );
            let propagated = engram_distance(&actual, &expected.repeat(rows), bound)?.0;
            defects += propagated;
            if !cell.text_mask[p] {
                ensure!(
                    actual == input.repeat(rows),
                    "Engram production run image-mask changed the residual bits"
                );
            }
            defects += engram_projection_proof(s, runtime, cell, operands)?;
            let projected: Vec<_> = cell
                .projection
                .iter()
                .map(|&v| bf16::from_bits(v as u16))
                .collect();
            s.memcpy_htod(
                &projected.repeat(rows),
                &mut runtime.projection.slice_mut(..projected.len() * rows),
            )?;
            s.memcpy_htod(
                &input.repeat(rows),
                &mut hc.stream.slice_mut(..input.len() * rows),
            )?;
            let mut execute = || -> Result<()> {
                runtime.layers[index].plans[rows - 1].1.run(s)?;
                s.memcpy_dtod(
                    &runtime.output.slice(..input.len() * rows),
                    &mut hc.stream.slice_mut(..input.len() * rows),
                )?;
                Ok(())
            };
            if graph {
                s.synchronize()?;
                crate::backend::cuda::moe::testing::capture(s, &mut execute)?.launch()?;
            } else {
                execute()?;
            }
            let actual = s.clone_dtoh(&hc.stream.slice(..input.len() * rows))?;
            let (beyond, max) = engram_distance(&actual, &expected.repeat(rows), bound)?;
            let exempt = if beyond > 0 {
                let per_row = engram_store_proof(
                    s,
                    runtime,
                    cell,
                    &actual[..input.len()],
                    &expected,
                    bound,
                    hc.binding.params.norm_eps,
                )?;
                per_row * rows
            } else {
                0
            };
            defects += beyond - exempt;
            if !cell.text_mask[p] {
                ensure!(
                    actual == input.repeat(rows),
                    "Engram image-mask changed the residual bits"
                );
            }
            println!(
                "ENGRAM_BOUNDARY key={} rows={rows} graph={graph} max={max:e} bound={bound:e} beyond={beyond} exempt={exempt} propagated={propagated} isolation=all_upstream",
                cell.key
            );
        }
    }
    state.set_sequence(s, p as u32, 1, runtime.rows as u32)?;
    let mut controls = [0; 3];
    if cell.text_mask[p] {
        let mut rotated = records.clone();
        rotated.rotate_left(crate::models::engram::ENGRAM_NATIVE_ROW_BYTES);
        for (control, count) in controls.iter_mut().enumerate() {
            s.memcpy_htod(&input, &mut hc.stream.slice_mut(..input.len()))?;
            s.memcpy_htod(
                if control == 0 { &rotated } else { &records },
                &mut runtime.layers[index].records.slice_mut(..record_size),
            )?;
            runtime.mask.update(s, 1, Some(&[control != 1]))?;
            if control != 2 {
                runtime.run(s, cell.layer, 1, hc)?;
            }
            let actual = s.clone_dtoh(&hc.stream.slice(..input.len()))?;
            *count = engram_distance(&actual, &expected, bound)?.0;
        }
    }
    println!(
        "ENGRAM_CONTROLS key={} rotated={} inverted_mask={} skipped={}",
        cell.key, controls[0], controls[1], controls[2]
    );
    Ok((defects, controls))
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA device, FF_DS41_GPU_WINDOW=granted, F3_MODEL, F3_FIXTURE, FF_DEEPSEEK_ENGRAM_THRESHOLDS and FLYINGFISH_RUNTIME_DIR"]
fn deepseek_engram_matches_model_definition() -> Result<()> {
    ensure!(
        std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window required"
    );
    let model = env_path("F3_MODEL")?;
    let fixture = env_path("F3_FIXTURE")?;
    #[derive(serde::Deserialize)]
    struct Fixture {
        cells: Vec<EngramCell>,
    }
    #[derive(serde::Deserialize)]
    struct Operands {
        reference_only: bool,
        candidate_values_read: bool,
        cells: Vec<EngramOperands>,
    }
    #[derive(serde::Deserialize)]
    struct Freeze {
        reference_only: bool,
        candidate_seen: bool,
        bands: Vec<EngramBand>,
    }
    let cells: Fixture = serde_json::from_slice(&std::fs::read(fixture.join("fixture.json"))?)?;
    let freeze: Freeze =
        serde_json::from_slice(&std::fs::read(env_path("FF_DEEPSEEK_ENGRAM_THRESHOLDS")?)?)?;
    ensure!(
        freeze.reference_only
            && !freeze.candidate_seen
            && cells.cells.len() == 32
            && freeze.bands.len() == 32,
        "Engram reference freeze scope"
    );
    let settings = Settings {
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: false,
        draft_model: None,
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::generate::kv::KvFormat::Bf16,
        runtime_dir: Some(PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?)),
    };
    let spec = ModelSpec::read(&model)?;
    let operands: Operands =
        serde_json::from_slice(&std::fs::read(fixture.join("operands.json"))?)?;
    ensure!(
        operands.reference_only && !operands.candidate_values_read && operands.cells.len() == 32,
        "Engram operand provenance"
    );
    let mapped = crate::format::checkpoint::MappedCheckpoint::open(&model)?;
    let manifest = mapped.manifest(&spec, crate::format::checkpoint::LoadPolicy::TextOnly)?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let mut runtime = DeepseekEngram::new(&device, &spec, &manifest, &model, &settings, 272)?;
    let mut hc = HcRuntime::new(
        &device.ctx,
        s,
        deepseek_hc_binding(&spec)?,
        40,
        runtime.rows,
    )?;
    let mut state = crate::backend::cuda::engine::mixer_state::StateStore::new(&spec, 272, s)?;
    crate::backend::cuda::weights::checkpoint_mapped(
        &mapped,
        &device,
        Some(&manifest),
        false,
        |loader| {
            runtime.load_weights(loader)?;
            for (name, entry) in &manifest.entries {
                if entry.load && !(name.contains(".engram.") && !name.contains(".engram.embed.")) {
                    loader.defer(name)?;
                }
            }
            Ok(())
        },
    )?;
    runtime.bind(&device, &hc, state.seq_ref(s)?, spec.rms_eps)?;
    let mut defects = 0;
    let mut controls = [[0usize; 3]; 2];
    for cell in &cells.cells {
        let band = freeze
            .bands
            .iter()
            .find(|v| v.key == cell.key)
            .context("missing Engram frozen band")?;
        ensure!(
            band.bound.is_finite()
                && band.bound >= 0.0
                && band.bound == (3.0 * band.spread).max(band.analytic),
            "invalid Engram band"
        );
        let (bad, killed) = engram_gate_case(
            &device,
            &mut runtime,
            &mut hc,
            &mut state,
            cell,
            band.bound,
            operands
                .cells
                .iter()
                .find(|v| v.key == cell.key)
                .context("missing Engram recorded operands")?,
        )?;
        defects += bad;
        let layer = usize::from(cell.layer == 14);
        for (total, count) in controls[layer].iter_mut().zip(killed) {
            *total += count;
        }
    }
    ensure!(
        controls.iter().flatten().all(|&v| v > 0),
        "Engram control escaped: {controls:?}"
    );
    println!(
        "{} deepseek_engram_matches_model_definition cells=32 executions=128 defects={defects} controls={controls:?} image_mask=bit_exact",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(
        defects == 0,
        "Engram post-residual boundary defects={defects}"
    );
    Ok(())
}
