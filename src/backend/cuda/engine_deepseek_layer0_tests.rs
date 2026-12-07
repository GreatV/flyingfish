// GPU gate: run in a granted window with FF_DS41_GPU_WINDOW=granted via
//   cargo test d1_layer0_matches_model_definition --lib -- --exact --ignored --test-threads=1
// FF_DS41_MODEL holds the publisher checkpoint directory and
// FF_DEEPSEEK_LAYER0_FIXTURE holds the publisher layer fixture.
#[test]
#[ignore = "requires coordinator-granted GPU window; FF_DS41_GPU_WINDOW=granted, FF_DS41_MODEL and FF_DEEPSEEK_LAYER0_FIXTURE"]
fn d1_layer0_matches_model_definition() -> Result<()> {
    use serde::Deserialize;
    // 2026-10-28 07:03:37 UTC: isolated-layer band = max(3*spread, analytic).
    const TF_POSITIONS: [usize; 9] = [0, 1, 2, 63, 64, 126, 127, 128, 129];
    // Fixture parameters of the recorded layer-0 model-definition run.
    const SEED_POSITIONS: usize = 129;
    const DECODE_POSITIONS: usize = 1;
    const STREAM_COPIES: usize = 4;
    const HIDDEN: usize = 5120;
    const STREAM_WIDTH: usize = STREAM_COPIES * HIDDEN;
    const HC_PRE_CALLS: usize = 2;
    const ATTN_CALLS: usize = 1;
    const FFN_CALLS: usize = 1;
    // layer0_pattern: amplitude * sin(seed * phi + index * phi') in f64,
    // rounded once to bf16.
    const PATTERN_SEED: f64 = 20261026.0;
    const PATTERN_AMPLITUDE: f64 = 0.75;
    // Bit patterns of the fixture generator literals (f64::consts has no
    // PHI and the decimal literals trip the approximate-constant lint).
    const PATTERN_PHI: f64 = f64::from_bits(0x3FF9_E377_9B97_F4A8);
    const PATTERN_PHI_FRAGMENT: f64 = f64::from_bits(0x3FE3_C6EF_372F_E950);

    type F32Map3 = Vec<Vec<Vec<f32>>>;

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct FrozenBand {
        spread: f64,
        analytic: f64,
        bound: f64,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Layer0Thresholds {
        layer: usize,
        positions: Vec<usize>,
        bands: std::collections::BTreeMap<String, Vec<FrozenBand>>,
    }

    /// One hc_mixes invocation: (pre, post, comb).
    #[derive(Deserialize)]
    struct HcMixesCall(F32Map3, F32Map3, Vec<Vec<Vec<Vec<f32>>>>);

    #[derive(Deserialize)]
    struct Provenance {
        revision: String,
        producer: String,
    }

    #[derive(Deserialize)]
    struct Layer0Document {
        layer: u64,
        provenance: Option<Provenance>,
        seed_positions: u64,
        window: u64,
        runs: std::collections::BTreeMap<String, Vec<Layer0Record>>,
    }

    #[derive(Deserialize)]
    struct Layer0Record {
        phase: String,
        start_pos: u64,
        stream: Vec<Vec<i16>>,
        pre_mix: Vec<Vec<Vec<f32>>>,
        carried_pre_mix: Option<Vec<Vec<Vec<f32>>>>,
        // Fixture v2 decode records: the full latent K ring entering
        // position 129 as [window][head_dim] bf16 bits, slot-major at
        // slot = position % window (the publisher ring covers positions
        // 1..128 at slots 1..127,0 after the seed call).
        ring_kv: Option<Vec<Vec<i16>>>,
        // Fixture v4 seed records: the input stream rows at the
        // teacher-forced seed positions, bit-exact, keyed by position.
        tf_streams: Option<std::collections::BTreeMap<String, Vec<Vec<i16>>>>,
        // Fixture v4 seed records: every per-position latent K row the
        // prefill call produced, [seed_positions][head_dim] bf16 bits
        // (the ring entering any position p assembles from rows < p).
        seed_kvs: Option<Vec<Vec<i16>>>,
        // Fixture v7: the publisher's own E4M3 codes and E8M0 scales per position, injected
        // into the ring as bytes.
        seed_k_codes: Option<Vec<Vec<u8>>>,
        seed_k_scales: Option<Vec<Vec<u8>>>,
        // One call: (pre, post, comb) as recorded per hc_mixes invocation.
        mixes: Vec<HcMixesCall>,
        collapse: Vec<Vec<Vec<Vec<i16>>>>,
        attn: Vec<Vec<Vec<Vec<i16>>>>,
        expand: Vec<Vec<Vec<Vec<Vec<i16>>>>>,
        ffn: Vec<Vec<Vec<Vec<i16>>>>,
    }

    /// Flattened per-call boundaries of one fixture record; `stream` is the
    /// single recorded input row of the record (the last seed row, or the
    /// decode row), not one row per position.
    struct StepRecords {
        stream: Vec<bf16>,
        stream_raw: Vec<i16>,
        pre_mix: Vec<f64>,
        carried: Option<Vec<f64>>,
        mixes: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)>,
        collapse: Vec<Vec<bf16>>,
        attn: Vec<Vec<bf16>>,
        expand: Vec<Vec<bf16>>,
        ffn: Vec<Vec<bf16>>,
    }

    fn bits(value: i16) -> bf16 {
        bf16::from_bits(value as u16)
    }

    /// E4M3 code to value; the ring holds finite codes only.
    fn e4m3_value(code: u8) -> f64 {
        let sign = if code & 0x80 != 0 { -1.0 } else { 1.0 };
        let magnitude = code & 0x7f;
        let exponent = i32::from(magnitude >> 3);
        let mantissa = i32::from(magnitude & 7);
        let value = if exponent == 0 {
            f64::from(mantissa) / 512.0
        } else {
            (1.0 + f64::from(mantissa) / 8.0) * (f64::from(exponent) - 7.0).exp2()
        };
        sign * value
    }

    fn e8m0_value(code: u8) -> f64 {
        (f64::from(code) - 127.0).exp2()
    }

    fn bf16_bits_to_f64(value: u16) -> f64 {
        f64::from(f32::from_bits(u32::from(value) << 16))
    }

    /// Round to BF16 (nearest, ties to even) and return the bits.
    fn f64_to_bf16_bits(value: f64) -> u16 {
        let bits = (value as f32).to_bits();
        ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) as u16
    }

    // record.stream: [copies][hidden] bf16 bits.
    fn stream_bits(label: &str, rows: &[Vec<i16>]) -> Result<Vec<bf16>> {
        ensure!(
            rows.len() == STREAM_COPIES && rows.iter().all(|row| row.len() == HIDDEN),
            "{label} stream holds {} rows of {}; the layout is [{STREAM_COPIES}][{HIDDEN}]",
            rows.len(),
            rows.first().map_or(0, |row| row.len()),
        );
        Ok(rows.iter().flatten().map(|&value| bits(value)).collect())
    }

    // collapse/attn/ffn call: [1][seq][hidden] bf16 bits.
    fn hidden_bits(
        label: &str,
        name: &str,
        call: &[Vec<Vec<i16>>],
        seq: usize,
    ) -> Result<Vec<bf16>> {
        ensure!(
            call.len() == 1
                && call[0].len() == seq
                && call[0].iter().all(|row| row.len() == HIDDEN),
            "{label} {name} holds {}x{}x{} bits; the layout is [1][{seq}][{HIDDEN}]",
            call.len(),
            call.first().map_or(0, |batch| batch.len()),
            call.first()
                .and_then(|batch| batch.first())
                .map_or(0, |row| row.len()),
        );
        Ok(call[0].iter().flatten().map(|&value| bits(value)).collect())
    }

    // expand call: [1][seq][copies][hidden] bf16 bits.
    fn stream_width_bits(
        label: &str,
        name: &str,
        call: &[Vec<Vec<Vec<i16>>>],
        seq: usize,
    ) -> Result<Vec<bf16>> {
        ensure!(
            call.len() == 1 && call[0].len() == seq,
            "{label} {name} holds {} batches of {} rows; the layout starts [1][{seq}]",
            call.len(),
            call.first().map_or(0, |batch| batch.len()),
        );
        let flat: Vec<i16> = call[0].iter().flatten().flatten().copied().collect();
        ensure!(
            flat.len() == seq * STREAM_WIDTH,
            "{label} {name} holds {} bits; the layout needs {seq}x{STREAM_WIDTH}",
            flat.len(),
        );
        Ok(flat.iter().map(|&value| bits(value)).collect())
    }

    // pre_mix, mixes pre/post: [1][seq][copies] f32.
    fn mix_coefficients(
        label: &str,
        name: &str,
        call: &[Vec<Vec<f32>>],
        seq: usize,
    ) -> Result<Vec<f64>> {
        ensure!(
            call.len() == 1
                && call[0].len() == seq
                && call[0].iter().all(|row| row.len() == STREAM_COPIES),
            "{label} {name} holds {}x{}x{} values; the layout is [1][{seq}][{STREAM_COPIES}]",
            call.len(),
            call.first().map_or(0, |batch| batch.len()),
            call.first()
                .and_then(|batch| batch.first())
                .map_or(0, |row| row.len()),
        );
        Ok(call[0]
            .iter()
            .flatten()
            .map(|&value| f64::from(value))
            .collect())
    }

    // mixes comb: [1][seq][copies][copies] f32, rows indexed [j=out, k=in].
    fn comb_coefficients(
        label: &str,
        name: &str,
        call: &[Vec<Vec<Vec<f32>>>],
        seq: usize,
    ) -> Result<Vec<f64>> {
        ensure!(
            call.len() == 1 && call[0].len() == seq,
            "{label} {name} holds {} batches of {} rows; the layout starts [1][{seq}]",
            call.len(),
            call.first().map_or(0, |batch| batch.len()),
        );
        let flat: Vec<f32> = call[0].iter().flatten().flatten().copied().collect();
        ensure!(
            flat.len() == seq * STREAM_COPIES * STREAM_COPIES,
            "{label} {name} holds {} values; the layout needs {seq}x{STREAM_COPIES}x{STREAM_COPIES}",
            flat.len(),
        );
        Ok(flat.iter().map(|&value| f64::from(value)).collect())
    }

    fn step_records(label: &str, record: &Layer0Record, seq: usize) -> Result<StepRecords> {
        let mut mixes = Vec::with_capacity(record.mixes.len());
        for (call, hc_call) in record.mixes.iter().enumerate() {
            let (pre, post, comb) = (&hc_call.0, &hc_call.1, &hc_call.2);
            mixes.push((
                mix_coefficients(label, &format!("mixes[{call}].pre"), pre, seq)?,
                mix_coefficients(label, &format!("mixes[{call}].post"), post, seq)?,
                comb_coefficients(label, &format!("mixes[{call}].comb"), comb, seq)?,
            ));
        }
        ensure!(
            mixes.len() == HC_PRE_CALLS,
            "{label} records {} hc_mixes calls; the block runs one per HcPre",
            mixes.len(),
        );
        let mut collapse = Vec::with_capacity(record.collapse.len());
        for (call, tensor) in record.collapse.iter().enumerate() {
            collapse.push(hidden_bits(
                label,
                &format!("collapse[{call}]"),
                tensor,
                seq,
            )?);
        }
        ensure!(
            collapse.len() == HC_PRE_CALLS,
            "{label} records {} hc_pre calls; the block runs {HC_PRE_CALLS}",
            collapse.len(),
        );
        let mut attn = Vec::with_capacity(record.attn.len());
        for (call, tensor) in record.attn.iter().enumerate() {
            attn.push(hidden_bits(label, &format!("attn[{call}]"), tensor, seq)?);
        }
        ensure!(
            attn.len() == ATTN_CALLS,
            "{label} records {} attn calls; the block runs {ATTN_CALLS}",
            attn.len(),
        );
        let mut expand = Vec::with_capacity(record.expand.len());
        for (call, tensor) in record.expand.iter().enumerate() {
            expand.push(stream_width_bits(
                label,
                &format!("expand[{call}]"),
                tensor,
                seq,
            )?);
        }
        ensure!(
            expand.len() == HC_PRE_CALLS,
            "{label} records {} hc_post calls; the block runs {HC_PRE_CALLS}",
            expand.len(),
        );
        let mut ffn = Vec::with_capacity(record.ffn.len());
        for (call, tensor) in record.ffn.iter().enumerate() {
            ffn.push(hidden_bits(label, &format!("ffn[{call}]"), tensor, seq)?);
        }
        ensure!(
            ffn.len() == FFN_CALLS,
            "{label} records {} ffn calls; the block runs {FFN_CALLS}",
            ffn.len(),
        );
        let carried = record
            .carried_pre_mix
            .as_ref()
            .map(|tensor| mix_coefficients(label, "carried_pre_mix", tensor, 1))
            .transpose()?;
        Ok(StepRecords {
            stream_raw: record.stream.concat(),
            stream: stream_bits(label, &record.stream)?,
            pre_mix: mix_coefficients(label, "pre_mix", &record.pre_mix, seq)?,
            carried,
            mixes,
            collapse,
            attn,
            expand,
            ffn,
        })
    }

    /// Per-boundary margin: max |delta| over the run plus the count and the
    /// first element beyond tolerance.
    struct Margin {
        name: &'static str,
        rule: &'static str,
        compared: usize,
        beyond: usize,
        max_abs: f64,
        first: Option<((usize, usize), f64, f64)>,
    }

    impl Margin {
        fn new(name: &'static str, rule: &'static str) -> Self {
            Self {
                name,
                rule,
                compared: 0,
                beyond: 0,
                max_abs: 0.0,
                first: None,
            }
        }

        fn f64s(&mut self, position: usize, got: &[f32], want: &[f64], tol: f64) {
            self.compare_lengths(got.len(), want.len());
            for (index, (got, want)) in got.iter().zip(want).enumerate() {
                let (got, want) = (f64::from(*got), *want);
                self.abs_delta(position, index, got, want, |abs| abs > tol);
            }
        }

        fn bf16s(&mut self, position: usize, got: &[bf16], want: &[bf16], abs_tol: f64) {
            self.compare_lengths(got.len(), want.len());
            for (index, (got, want)) in got.iter().zip(want).enumerate() {
                assert!(
                    got.is_finite() && want.is_finite(),
                    "non-finite boundary {}",
                    self.name
                );
                let abs = (f64::from(got.to_f32()) - f64::from(want.to_f32())).abs();
                self.compared += 1;
                self.max_abs = self.max_abs.max(abs);
                if abs > abs_tol {
                    self.beyond += 1;
                    if self.first.is_none() {
                        self.first = Some((
                            (position, index),
                            f64::from(got.to_f32()),
                            f64::from(want.to_f32()),
                        ));
                    }
                }
            }
        }

        fn compare_lengths(&self, got: usize, want: usize) {
            assert_eq!(
                got, want,
                "boundary {} compares {} against {} elements",
                self.name, got, want
            );
        }

        fn abs_delta(
            &mut self,
            position: usize,
            index: usize,
            got: f64,
            want: f64,
            beyond: impl Fn(f64) -> bool,
        ) {
            assert!(
                got.is_finite() && want.is_finite(),
                "non-finite boundary {}",
                self.name
            );
            let abs = (got - want).abs();
            self.compared += 1;
            self.max_abs = self.max_abs.max(abs);
            if beyond(abs) {
                self.beyond += 1;
                if self.first.is_none() {
                    self.first = Some(((position, index), got, want));
                }
            }
        }
    }

    // FP64 mixes of one hc call over the operands the engine consumed: the
    // uploaded fn/base/scale bytes and the stream row, in the definition's
    // form. The publisher's value is the third column of `hc_diag`.
    fn hc_mixes_f64(
        stream: &[bf16],
        weights: &(Vec<u8>, Vec<u8>, Vec<u8>),
        params: &HcParams,
    ) -> (Vec<f64>, Vec<f64>) {
        let (mult, hidden) = (params.mult as usize, params.hidden as usize);
        let (eps, norm_eps) = (f64::from(params.eps), f64::from(params.norm_eps));
        let (fn_bytes, base_bytes, scale_bytes) = (&weights.0, &weights.1, &weights.2);
        let n = mult * hidden;
        let basis = 2 * mult + mult * mult;
        assert_eq!(
            stream.len(),
            n,
            "hc mix stream holds {} elements; needs {n}",
            stream.len()
        );
        let f32s = |bytes: &[u8]| -> Vec<f64> {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f64::from(f32::from_le_bytes(*chunk)))
                .collect()
        };
        let (fn_w, base, scale) = (f32s(fn_bytes), f32s(base_bytes), f32s(scale_bytes));
        assert_eq!(
            fn_w.len(),
            basis * n,
            "hc fn holds {} elements; needs {}",
            fn_w.len(),
            basis * n
        );
        let x: Vec<f64> = stream.iter().map(|v| f64::from(v.to_f32())).collect();
        let mean = x.iter().map(|v| v * v).sum::<f64>() / n as f64;
        let rsqrt = 1.0 / (mean + norm_eps).sqrt();
        let mix: Vec<f64> = (0..basis)
            .map(|c| {
                let row = &fn_w[c * n..(c + 1) * n];
                row.iter()
                    .zip(&x)
                    .map(|(weight, value)| weight * value)
                    .sum::<f64>()
                    * rsqrt
            })
            .collect();
        let pre = (0..mult)
            .map(|j| 1.0 / (1.0 + (-(mix[j] * scale[0] + base[j])).exp()) + eps)
            .collect();
        let post = (0..mult)
            .map(|j| {
                let u = mix[mult + j] * scale[1] + base[mult + j];
                2.0 * (1.0 / (1.0 + (-u).exp()))
            })
            .collect();
        (pre, post)
    }

    // One line per element beyond its band, carrying the FP64 value of the
    // same operands: engine-vs-FP64 is the reduction, FP64-vs-publisher is
    // the operands.
    fn hc_diag(
        label: &str,
        position: usize,
        engine: &[f32],
        publisher: &[f64],
        reference: &[f64],
        tol: f64,
    ) {
        for (index, ((got, want), reference)) in
            engine.iter().zip(publisher).zip(reference).enumerate()
        {
            let (got, want, reference) = (f64::from(*got), *want, *reference);
            if (got - want).abs() > tol {
                println!(
                    "LAYER0 diag {label} pos={position} j={index} engine={got:.9} \
                         publisher={want:.9} f64={reference:.9} eng-pub={:.3e} eng-f64={:.3e} \
                         pub-f64={:.3e}",
                    (got - want).abs(),
                    (got - reference).abs(),
                    (want - reference).abs(),
                );
            }
        }
    }

    // Informational divergence of one informational position: RMS over
    // the f32 values of two bf16 rows; no assert reads it.
    fn rms_divergence(got: &[bf16], want: &[bf16]) -> f64 {
        let sum: f64 = got
            .iter()
            .zip(want)
            .map(|(got, want)| {
                let delta = f64::from(got.to_f32()) - f64::from(want.to_f32());
                delta * delta
            })
            .sum();
        (sum / got.len() as f64).sqrt()
    }

    // One boundary's max and RMS divergence: the profile that shows which
    // stage a layer's divergence starts at.
    fn profile(cell: &str, got: &[bf16], want: &[bf16]) -> Result<(f64, f64)> {
        let (max, _) = crate::verify::max_abs_rmse(cell, got, want)?;
        Ok((max, rms_divergence(got, want)))
    }

    ensure!(
        std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let model_dir = PathBuf::from(
        std::env::var_os("FF_DS41_MODEL")
            .context("FF_DS41_MODEL missing: the publisher checkpoint directory is required")?,
    );
    let fixture_path = PathBuf::from(std::env::var_os("FF_DEEPSEEK_LAYER0_FIXTURE").context(
        "FF_DEEPSEEK_LAYER0_FIXTURE missing: the recorded publisher layer-0 fixture is required",
    )?);
    let thresholds_path = env_path("FF_DEEPSEEK_LAYER0_THRESHOLDS")?;
    let reference_dir = PathBuf::from(std::env::var_os("FF_DS41_LAYER0_REFERENCE_DIR").context(
        "FF_DS41_LAYER0_REFERENCE_DIR missing: the publisher's exact rows are required",
    )?);
    let thresholds: Layer0Thresholds = serde_json::from_reader(
        std::fs::File::open(&thresholds_path)
            .with_context(|| format!("open frozen bands {}", thresholds_path.display()))?,
    )?;
    ensure!(
        thresholds.layer == 0 && thresholds.positions == TF_POSITIONS,
        "frozen bands do not cover layer0 teacher-forced positions",
    );
    let names = [
        "attn_pre",
        "attn_post",
        "attn_comb",
        "ffn_pre",
        "ffn_post",
        "ffn_comb",
        "collapse_attn",
        "collapse_ffn",
        "attn",
        "ffn",
        "expand_attn",
        "expand_ffn",
        "carried_pre",
    ];
    ensure!(
        thresholds.bands.len() == names.len(),
        "frozen boundary count"
    );
    for name in names {
        let values = thresholds
            .bands
            .get(name)
            .with_context(|| format!("missing frozen boundary {name}"))?;
        ensure!(
            values.len() == TF_POSITIONS.len(),
            "frozen position count for {name}"
        );
        for value in values {
            ensure!(
                [value.spread, value.analytic, value.bound]
                    .iter()
                    .all(|v| v.is_finite() && *v >= 0.0)
                    // 2026-10-28 dsflash (D1 lead): the frozen file is data written by an
                    // external tool, and a decimal round-trip can move a value by one ulp
                    // (serde_json's fast float path against the writer's repr). The rule is
                    // unchanged: the tolerance covers the round-trip, not the threshold.
                    && value.bound >= (3.0 * value.spread).max(value.analytic)
                    && value.bound
                        <= (3.0 * value.spread).max(value.analytic)
                            * (1.0 + 4.0 * f64::EPSILON),
                "invalid max(3*spread, analytic) band for {name}: spread={:?} analytic={:?} bound={:?}",
                value.spread,
                value.analytic,
                value.bound,
            );
        }
    }
    // Extra diagnostic positions have no frozen band: they print and never assert.
    let band = |name: &str, position: usize| {
        if position < TF_POSITIONS.len() {
            thresholds.bands[name][position].bound
        } else {
            f64::INFINITY
        }
    };
    let document: Layer0Document = serde_json::from_reader(
        std::fs::File::open(&fixture_path)
            .with_context(|| format!("open {}", fixture_path.display()))?,
    )
    .with_context(|| format!("parse layer-0 fixture {}", fixture_path.display()))?;
    ensure!(document.layer == 0, "fixture layer {}", document.layer);
    // The recorded per-position K rows must come from the gated revision: a fixture from
    // another revision injects rows the publisher never used.
    let provenance = document
        .provenance
        .as_ref()
        .context("fixture carries no provenance: revision and producer are required")?;
    ensure!(
        provenance.revision == "DeepSeek-V4.1-Flash-1017",
        "fixture revision {} is not DeepSeek-V4.1-Flash-1017",
        provenance.revision,
    );
    ensure!(
        !provenance.producer.is_empty(),
        "fixture provenance carries no producer",
    );
    ensure!(
        document.seed_positions as usize == SEED_POSITIONS,
        "fixture seed_positions {} is not {SEED_POSITIONS}",
        document.seed_positions,
    );
    let runtime_missing = "DeepSeek-V4.1 mHC runtime is not bound";
    let carry_missing = "mHC carried pre-mix is not bound";
    let input_run = document
        .runs
        .get("input")
        .with_context(|| format!("fixture runs hold no input run: {:?}", document.runs.keys()))?;
    let control_run = document.runs.get("control").with_context(|| {
        format!(
            "fixture runs hold no control run: {:?}",
            document.runs.keys()
        )
    })?;
    ensure!(
        input_run.len() == 2 && control_run.len() == 2,
        "fixture runs hold {} and {} records; each run is one seed and one decode record",
        input_run.len(),
        control_run.len(),
    );
    ensure!(
        input_run[0].phase == "seed"
            && input_run[0].start_pos == 0
            && input_run[1].phase == "decode"
            && input_run[1].start_pos as usize == SEED_POSITIONS,
        "input run phases are {}/{:?} at starts {}/{}",
        input_run[0].phase,
        input_run[1].phase,
        input_run[0].start_pos,
        input_run[1].start_pos,
    );
    let seed_steps = step_records("input seed", &input_run[0], SEED_POSITIONS)?;
    let decode_steps = step_records("input decode", &input_run[1], DECODE_POSITIONS)?;
    let control_decode = step_records("control decode", &control_run[1], DECODE_POSITIONS)?;
    let differing = decode_steps.expand[1]
        .iter()
        .zip(&control_decode.expand[1])
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    ensure!(
        differing > 0,
        "fixture input and control decode final streams are byte-identical",
    );
    // The recording holds the last seed row and the decode row only; the
    // first SEED_POSITIONS-1 rows regenerate from the frozen pattern, and
    // the recorded last row pins the regeneration bit-exactly.
    let pattern_row = |first: usize| -> Vec<bf16> {
        (first..first + STREAM_WIDTH)
            .map(|index| {
                bf16::from_f64(
                    PATTERN_AMPLITUDE
                        * (PATTERN_SEED * PATTERN_PHI + index as f64 * PATTERN_PHI_FRAGMENT).sin(),
                )
            })
            .collect()
    };
    let regenerated = pattern_row((SEED_POSITIONS - 1) * STREAM_WIDTH);
    // Wiring control: the regeneration formula is right when the row
    // matches the recording beyond platform sin() disagreement — the
    // publisher computes sin through torch's libm, the gate through
    // Rust's, and a 1-ulp argument difference can flip one bf16
    // rounding. At most 4 of 20480 elements, each within one bf16 ulp.
    let mut pattern_mismatches = 0usize;
    for (a, raw) in regenerated.iter().zip(&seed_steps.stream_raw) {
        let b = bits(*raw);
        if a.to_bits() != b.to_bits() {
            let (ha, la) = (a.to_bits() as i16, b.to_bits() as i16);
            let flipped = (ha - la).abs();
            ensure!(
                flipped <= 1,
                "regenerated seed row differs beyond one bf16 ulp: {a:?} vs {b:?}"
            );
            pattern_mismatches += 1;
        }
    }
    ensure!(
        pattern_mismatches <= 4,
        "regenerated layer0_pattern seed row {} differs from the recorded stream at {pattern_mismatches} of {STREAM_WIDTH} elements",
        SEED_POSITIONS - 1,
    );

    let runtime_dir =
        std::env::temp_dir().join(format!("flyingfish-deepseek-layer0-{}", std::process::id()));
    std::fs::create_dir_all(&runtime_dir)?;
    let settings = Settings {
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: false,
        draft_model: None,
        runtime_dir: Some(runtime_dir.clone()),
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::kv::KvFormat::Bf16,
    };
    let mut engine = Engine::load(
        &model_dir,
        0,
        SEED_POSITIONS + DECODE_POSITIONS,
        None,
        settings,
    )?;
    let device = engine.device.clone();
    let s = &device.stream;
    let params = engine.hc.as_ref().context(runtime_missing)?.binding.params;
    ensure!(
        params.mult as usize == STREAM_COPIES,
        "engine hc_mult {} is not {STREAM_COPIES}",
        params.mult,
    );
    ensure!(
        params.hidden as usize == HIDDEN,
        "engine hidden {} is not {HIDDEN}",
        params.hidden,
    );
    let geometry = MixerGeometry::new(&engine.model_spec)?;
    ensure!(
        geometry.window as u64 == document.window,
        "engine attention window {} is not the fixture window {}",
        geometry.window,
        document.window,
    );
    let mixer_kind = engine.model_spec.layers[0].mixer;
    let mut scratch = s.alloc_zeros(HIDDEN)?;
    // Layer-0 hc weights as uploaded: the FP64 mixes reference reads these,
    // not the checkpoint, so the reference shares the engine's operands.
    let hc_attn_bytes = engine
        .hc
        .as_ref()
        .context(runtime_missing)?
        .sublayer_weight_host(s, 0, HcSublayer::Attention)?;
    let hc_ffn_bytes = engine
        .hc
        .as_ref()
        .context(runtime_missing)?
        .sublayer_weight_host(s, 0, HcSublayer::Ffn)?;

    // One margin per frozen band: the attention HcPre (mixes[0]) and the
    // FFN HcPre (mixes[1]) carry separate bands and separate operands.
    let mut attn_pre = Margin::new("attn_pre", "max(3*spread, analytic)");
    let mut attn_post = Margin::new("attn_post", "max(3*spread, analytic)");
    let mut attn_comb = Margin::new("attn_comb", "max(3*spread, analytic)");
    let mut ffn_pre = Margin::new("ffn_pre", "max(3*spread, analytic)");
    let mut ffn_post = Margin::new("ffn_post", "max(3*spread, analytic)");
    let mut ffn_comb = Margin::new("ffn_comb", "max(3*spread, analytic)");
    let mut collapse_margin = Margin::new("collapse", "teacher-forced, freeze table");
    let mut attn_margin = Margin::new("attn", "teacher-forced, freeze table");
    let mut expand_margin = Margin::new("expand", "teacher-forced, freeze table");
    let mut ffn_margin = Margin::new("ffn", "teacher-forced, freeze table");
    let mut final_stream = Margin::new("final_stream", "teacher-forced, freeze table");
    let mut carried_margin = Margin::new("carried_pre_mix", "max(3*spread, analytic)");
    // Informational free-run statistics (ruling (3)): collected over the
    // whole 130-step run, printed, never asserted.
    let mut info_collapse = Margin::new("info_collapse", "free-run");
    let mut info_attn = Margin::new("info_attn", "free-run");
    let mut info_ffn = Margin::new("info_ffn", "free-run");
    let mut info_final = Margin::new("info_final_stream", "free-run");
    let step = Step {
        rows: 1,
        input: Input::Ids,
        head: Head::None,
        mask: Mask::Causal,
    };
    let mut control_compared = 0usize;
    let mut control_beyond = 0usize;
    let window = geometry.window as usize;
    let tf_streams = input_run[0].tf_streams.as_ref().context(
        "layer-0 fixture v4 seed record carries no tf_streams: the bit-exact teacher-forced input rows are required",
    )?;
    let seed_kvs = input_run[0].seed_kvs.as_ref().context(
        "layer-0 fixture v4 seed record carries no seed_kvs: the per-position latent K rows are required",
    )?;
    ensure!(
        seed_kvs.len() == SEED_POSITIONS
            && seed_kvs.iter().all(|row| row.len() == geometry.head_dim),
        "input seed_kvs holds {} rows; the layout is [{SEED_POSITIONS}][{}]",
        seed_kvs.len(),
        geometry.head_dim,
    );
    let seed_k_codes = input_run[0].seed_k_codes.as_ref().context(
        "layer-0 fixture v7 seed record carries no seed_k_codes: the publisher's ring codes are required",
    )?;
    let seed_k_scales = input_run[0].seed_k_scales.as_ref().context(
        "layer-0 fixture v7 seed record carries no seed_k_scales: the publisher's ring scales are required",
    )?;
    ensure!(
        seed_k_codes.len() == SEED_POSITIONS
            && seed_k_codes
                .iter()
                .all(|row| row.len() == geometry.head_dim)
            && seed_k_scales.len() == SEED_POSITIONS
            && seed_k_scales
                .iter()
                .all(|row| row.len() == geometry.head_dim / 32),
        "seed_k_codes/seed_k_scales layouts are [{SEED_POSITIONS}][{}] / [{SEED_POSITIONS}][{}]",
        geometry.head_dim,
        geometry.head_dim / 32,
    );
    println!(
        "LAYER0 fixture seed0 block15 amax={:.6} fixture={}",
        seed_kvs[0][480..512]
            .iter()
            .map(|&v| f64::from(bits(v).to_f32().abs()))
            .fold(0.0f64, f64::max),
        fixture_path.display(),
    );
    let recorded_ring = input_run[1]
        .ring_kv
        .as_ref()
        .context("input decode record has no ring snapshot")?;
    ensure!(
        recorded_ring.len() == window
            && recorded_ring
                .iter()
                .all(|row| row.len() == geometry.head_dim),
        "recorded latent ring layout differs from [{window}, {}]",
        geometry.head_dim,
    );
    for (position, row) in seed_kvs.iter().enumerate() {
        let values: Vec<bf16> = row.iter().map(|&value| bits(value)).collect();
        let decoded = mix_decoded_acts(&values)?;
        ensure!(
            values
                .iter()
                .zip(decoded)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "publisher latent row {position} is not idempotent under native re-encoding",
        );
        if position >= SEED_POSITIONS - window {
            ensure!(
                &recorded_ring[position % window] == row,
                "assembled latent slot {} differs from the publisher snapshot",
                position % window,
            );
        }
    }
    let stream_row = |position: usize| -> Result<Vec<bf16>> {
        if position < SEED_POSITIONS - 1 {
            let raw = tf_streams
                .get(&position.to_string())
                .with_context(|| format!("tf_streams carries no row for position {position}"))?;
            stream_bits("tf_streams", raw)
        } else if position == SEED_POSITIONS - 1 {
            Ok(seed_steps.stream.clone())
        } else {
            Ok(decode_steps.stream.clone())
        }
    };
    // Teacher forcing (ruling (2)): the publisher's carried state — the
    // latent K ring rows for positions < p at slot pos % window, each
    // re-quantized through the shared block-32 rule into the engine ring
    // (the recorded rows are exact E4M3 grid points, so re-quantization
    // reproduces the publisher codes) — then exactly one engine step.
    macro_rules! inject_ring {
        ($position:expr) => {{
            let nblocks = geometry.head_dim / 32;
            let first = ($position).saturating_sub(window);
            let mut codes = vec![0u8; window * geometry.head_dim];
            let mut scales = vec![0u8; window * nblocks];
            for pos in first..($position) {
                let slot = pos % window;
                codes[slot * geometry.head_dim..(slot + 1) * geometry.head_dim]
                    .copy_from_slice(&seed_k_codes[pos]);
                scales[slot * nblocks..(slot + 1) * nblocks].copy_from_slice(&seed_k_scales[pos]);
            }
            let ring = engine.state.latent_ring_mut(0)?;
            s.memcpy_htod(&codes, &mut ring.codes)?;
            s.memcpy_htod(&scales, &mut ring.scales)?;
            if ($position) <= 2 {
                println!(
                    "LAYER0 inject pos={} slot0_scale={} publisher_slot0_scale={}",
                    $position, scales[15], seed_k_scales[0][15],
                );
            }
        }};
    }
    // Pass 1: free-run over all 130 steps with the engine's own state;
    // informational only.
    for position in 0..SEED_POSITIONS + DECODE_POSITIONS {
        let (records, index): (&StepRecords, usize) = if position < SEED_POSITIONS {
            (&seed_steps, position)
        } else {
            (&decode_steps, position - SEED_POSITIONS)
        };
        let input_row = if position < SEED_POSITIONS - 1 {
            pattern_row(position * STREAM_WIDTH)
        } else {
            stream_row(position)?
        };
        engine.prepare_step(step)?;
        engine.position = position;
        engine
            .state
            .set_sequence(s, position as u32, 1, engine.workspace_rows as u32)?;
        s.memcpy_htod(
            &input_row,
            &mut engine
                .hc
                .as_mut()
                .context(runtime_missing)?
                .stream
                .slice_mut(..STREAM_WIDTH),
        )?;
        if position < SEED_POSITIONS {
            let carried: Vec<f32> = records.pre_mix
                [index * STREAM_COPIES..(index + 1) * STREAM_COPIES]
                .iter()
                .map(|&value| value as f32)
                .collect();
            s.memcpy_htod(
                &carried,
                &mut engine
                    .hc
                    .as_mut()
                    .context(runtime_missing)?
                    .carry
                    .as_mut()
                    .context(carry_missing)?
                    .slice_mut(..STREAM_COPIES),
            )?;
        }
        engine.run_hc_stage(0, HcStage::Pre, 0, step)?;
        if position == 0 {
            // Planted wiring control (model.py:978-980): the attention
            // sublayer collapsing with its own pre instead of the carried
            // one must move the collapse beyond the same thresholds.
            engine.hc.as_mut().context(runtime_missing)?.hc_pre(
                &engine.device.stream,
                0,
                HcSublayer::Attention,
                HcPreSource::Own,
                1,
                &mut scratch,
            )?;
            let control_x: Vec<bf16> = s.clone_dtoh(&scratch.slice(..HIDDEN))?;
            control_compared = HIDDEN;
            control_beyond = control_x
                .iter()
                .zip(&records.collapse[0][..HIDDEN])
                .filter(|(got, want)| {
                    (f64::from(got.to_f32()) - f64::from(want.to_f32())).abs()
                        > band("collapse_attn", 0)
                })
                .count();
        }
        let x: Vec<bf16> = s.clone_dtoh(&engine.work.x.slice(..HIDDEN))?;
        info_collapse.bf16s(
            position,
            &x,
            &records.collapse[0][index * HIDDEN..(index + 1) * HIDDEN],
            f64::INFINITY,
        );
        engine.run_operator(Operator::Norm, 0, step, &mut None)?;
        engine.run_mixer(mixer_kind, 0, step, &mut None)?;
        let attn_out: Vec<bf16> = s.clone_dtoh(&engine.work.out.slice(..HIDDEN))?;
        info_attn.bf16s(
            position,
            &attn_out,
            &records.attn[0][index * HIDDEN..(index + 1) * HIDDEN],
            f64::INFINITY,
        );
        engine.run_hc_stage(3, HcStage::Post, 0, step)?;
        engine.run_hc_stage(4, HcStage::Pre, 0, step)?;
        let x: Vec<bf16> = s.clone_dtoh(&engine.work.x.slice(..HIDDEN))?;
        info_collapse.bf16s(
            position,
            &x,
            &records.collapse[1][index * HIDDEN..(index + 1) * HIDDEN],
            f64::INFINITY,
        );
        engine.run_operator(Operator::PostNorm, 0, step, &mut None)?;
        engine.run_ffn(0, step, &mut None)?;
        let ffn_out: Vec<bf16> = s.clone_dtoh(&engine.work.out.slice(..HIDDEN))?;
        info_ffn.bf16s(
            position,
            &ffn_out,
            &records.ffn[0][index * HIDDEN..(index + 1) * HIDDEN],
            f64::INFINITY,
        );
        engine.run_hc_stage(7, HcStage::Post, 0, step)?;
        let final_row = s.clone_dtoh(&engine.hc.as_ref().context(runtime_missing)?.stream)?;
        let final_row = final_row[..STREAM_WIDTH].to_vec();
        let want = &records.expand[1][index * STREAM_WIDTH..(index + 1) * STREAM_WIDTH];
        info_final.bf16s(position, &final_row, want, f64::INFINITY);
        println!(
            "LAYER0 freerun pos={position} final_stream_rms={:.3e}",
            rms_divergence(&final_row, want)
        );
    }
    ensure!(
        control_beyond > 0,
        "attention-own pre-mix control does not discriminate: {control_beyond} of {control_compared} collapse elements beyond tolerance",
    );
    // Pass 2: teacher-forced single steps at the sampled positions
    // (ruling (2)); positions ascend so the sequence cursor only moves
    // forward.
    let mut tf_positions = TF_POSITIONS.to_vec();
    if let Ok(extra) = std::env::var("FF_DS41_LAYER0_EXTRA_POSITIONS") {
        for field in extra.split(',') {
            let position = field.trim().parse::<usize>()?;
            ensure!(
                position < SEED_POSITIONS,
                "extra diagnostic position {position} is not a seed position"
            );
            tf_positions.push(position);
        }
        tf_positions.sort_unstable();
        println!("LAYER0 extra_positions {}", tf_positions.len());
    }
    let isolated_attn = std::env::var_os("FF_DS41_LAYER0_ISOLATED_ATTN").is_some();
    let isolated_ffn = std::env::var_os("FF_DS41_LAYER0_ISOLATED_FFN").is_some();
    println!(
        "LAYER0 gate mode={}",
        if isolated_attn {
            "isolated-attn"
        } else {
            "propagated"
        }
    );
    let (mut attn_exempt, mut attn_defect) = (0usize, 0usize);
    // 2026-10-29: diagnostic positions do not change frozen position indices.
    for &position in &tf_positions {
        let tf = TF_POSITIONS
            .iter()
            .position(|&frozen| frozen == position)
            .unwrap_or(TF_POSITIONS.len());
        let decode = position == SEED_POSITIONS;
        let (records, index): (&StepRecords, usize) = if position < SEED_POSITIONS {
            (&seed_steps, position)
        } else {
            (&decode_steps, position - SEED_POSITIONS)
        };
        let input_row = stream_row(position)?;
        engine.prepare_step(step)?;
        engine.position = position;
        engine
            .state
            .set_sequence(s, position as u32, 1, engine.workspace_rows as u32)?;
        s.memcpy_htod(
            &input_row,
            &mut engine
                .hc
                .as_mut()
                .context(runtime_missing)?
                .stream
                .slice_mut(..STREAM_WIDTH),
        )?;
        let carried: Vec<f32> = if decode {
            decode_steps
                .carried
                .as_ref()
                .context("input decode record carries no carried_pre_mix recording")?
                .iter()
                .map(|&value| value as f32)
                .collect()
        } else {
            records.pre_mix[index * STREAM_COPIES..(index + 1) * STREAM_COPIES]
                .iter()
                .map(|&value| value as f32)
                .collect()
        };
        s.memcpy_htod(
            &carried,
            &mut engine
                .hc
                .as_mut()
                .context(runtime_missing)?
                .carry
                .as_mut()
                .context(carry_missing)?
                .slice_mut(..STREAM_COPIES),
        )?;
        inject_ring!(position);
        println!("LAYER0 teacher_forced pos={position}");
        // Program stage 0 (HcPre): the attention mixes and the collapse
        // with the carried pre-mix.
        engine.run_hc_stage(0, HcStage::Pre, 0, step)?;
        let runtime = engine.hc.as_ref().context(runtime_missing)?;
        let mix_pre: Vec<f32> = s.clone_dtoh(&runtime.mix_pre.slice(..STREAM_COPIES))?;
        let mix_post: Vec<f32> = s.clone_dtoh(&runtime.mix_post.slice(..STREAM_COPIES))?;
        let mix_comb: Vec<f32> =
            s.clone_dtoh(&runtime.mix_comb.slice(..STREAM_COPIES * STREAM_COPIES))?;
        let want = &records.mixes[0];
        let (pre_f64, post_f64) = hc_mixes_f64(&input_row, &hc_attn_bytes, &params);
        let pre_rows = &want.0[index * STREAM_COPIES..(index + 1) * STREAM_COPIES];
        let post_rows = &want.1[index * STREAM_COPIES..(index + 1) * STREAM_COPIES];
        attn_pre.f64s(position, &mix_pre, pre_rows, band("attn_pre", tf));
        attn_post.f64s(position, &mix_post, post_rows, band("attn_post", tf));
        attn_comb.f64s(
            position,
            &mix_comb,
            &want.2[index * STREAM_COPIES * STREAM_COPIES
                ..(index + 1) * STREAM_COPIES * STREAM_COPIES],
            band("attn_comb", tf),
        );
        hc_diag(
            "attn_pre",
            position,
            &mix_pre,
            pre_rows,
            &pre_f64,
            band("attn_pre", tf),
        );
        hc_diag(
            "attn_post",
            position,
            &mix_post,
            post_rows,
            &post_f64,
            band("attn_post", tf),
        );
        let x: Vec<bf16> = s.clone_dtoh(&engine.work.x.slice(..HIDDEN))?;
        let want_collapse = &records.collapse[0][index * HIDDEN..(index + 1) * HIDDEN];
        collapse_margin.bf16s(position, &x, want_collapse, band("collapse_attn", tf));
        let (collapse_max, collapse_rms) =
            profile("deepseek.profile.collapse_attn", &x, want_collapse)?;
        if position == 0 {
            let carry: Vec<f32> = s.clone_dtoh(
                &engine
                    .hc
                    .as_ref()
                    .context(runtime_missing)?
                    .carry
                    .as_ref()
                    .context(carry_missing)?
                    .slice(..STREAM_COPIES),
            )?;
            let head = |row: &[bf16]| -> Vec<String> {
                row[..4]
                    .iter()
                    .map(|v| format!("{:.6}", v.to_f32()))
                    .collect()
            };
            println!("LAYER0 diag collapse_head pos=0 engine={:?}", head(&x));
            println!(
                "LAYER0 diag collapse_head pos=0 publisher={:?}",
                head(&records.collapse[0][..4])
            );
            println!("LAYER0 diag carry pos=0 {:?}", carry);
            println!("LAYER0 diag stream_copy0 {:?}", head(&input_row[..4]));
            println!(
                "LAYER0 diag stream_copy1 {:?}",
                head(&input_row[HIDDEN..HIDDEN + 4])
            );
        }
        engine.run_operator(Operator::Norm, 0, step, &mut None)?;
        engine.run_mixer(mixer_kind, 0, step, &mut None)?;
        if let Some(dir) = std::env::var_os("FF_DS41_LAYER0_DUMP_DIR") {
            let normed: Vec<bf16> = s.clone_dtoh(&engine.work.n.slice(..HIDDEN))?;
            let encode_normed: Vec<u8> = normed
                .iter()
                .flat_map(|value| value.to_bits().to_le_bytes())
                .collect();
            std::fs::write(
                PathBuf::from(&dir).join(format!("engine-xnorm-{position:03}.bin")),
                encode_normed,
            )?;
            let (codes, scales) = engine
                .deepseek_mixer
                .as_ref()
                .context("DeepSeek-V4.1 mixer runtime is not bound")?
                .activation_codes_host(s, 1, HIDDEN)?;
            std::fs::write(
                PathBuf::from(&dir).join(format!("engine-xcodes-{position:03}.bin")),
                &codes,
            )?;
            std::fs::write(
                PathBuf::from(&dir).join(format!("engine-xscales-{position:03}.bin")),
                &scales,
            )?;
            let dir = PathBuf::from(dir);
            let (o_row, _) = engine
                .deepseek_mixer
                .as_ref()
                .context("DeepSeek-V4.1 mixer runtime is not bound")?
                .attn_output_host(s, 1)?;
            let raw: Vec<u8> = o_row
                .iter()
                .flat_map(|value| value.to_bits().to_le_bytes())
                .collect();
            std::fs::write(dir.join(format!("engine-o-{position:03}.bin")), raw)?;
            let qkv = &engine.work.qkv;
            let (q_row, k_row) = engine
                .deepseek_mixer
                .as_ref()
                .context("DeepSeek-V4.1 mixer runtime is not bound")?
                .query_key_host(s, qkv, 1)?;
            let encode = |row: &[bf16]| -> Vec<u8> {
                row.iter()
                    .flat_map(|value| value.to_bits().to_le_bytes())
                    .collect()
            };
            std::fs::write(
                dir.join(format!("engine-q-{position:03}.bin")),
                encode(&q_row),
            )?;
            std::fs::write(
                dir.join(format!("engine-kv-{position:03}.bin")),
                encode(&k_row),
            )?;
            let lora_row = engine
                .deepseek_mixer
                .as_ref()
                .context("DeepSeek-V4.1 mixer runtime is not bound")?
                .query_latent_host(s, 1)?;
            std::fs::write(
                dir.join(format!("engine-qr-{position:03}.bin")),
                encode(&lora_row),
            )?;
        }
        let attn_out: Vec<bf16> = s.clone_dtoh(&engine.work.out.slice(..HIDDEN))?;
        let want_attn = &records.attn[0][index * HIDDEN..(index + 1) * HIDDEN];
        attn_margin.bf16s(position, &attn_out, want_attn, band("attn", tf));
        // Rule B (4d ruling 2026-10-28T18:43:08Z): an element beyond the attention band is
        // exempt only when some P_j of its head lies within the score-dot analytic bound of
        // a BF16 rounding boundary; every other beyond element is a defect.
        let attn_tol = band("attn", tf);
        if attn_tol.is_finite() {
            let beyond: Vec<usize> = attn_out
                .iter()
                .zip(want_attn)
                .enumerate()
                .filter(|(_, (got, want))| {
                    (f64::from(got.to_f32()) - f64::from(want.to_f32())).abs() > attn_tol
                })
                .map(|(index, _)| index)
                .collect();
            if !beyond.is_empty() {
                // Rule B at the projection (4d ruling 2026-10-28T20:04:47Z). The
                // attention kernel output is bit-exact against the record, so a beyond
                // element at this boundary is the wo_b store: exempt it when its
                // distance to the nearest BF16 boundary is within the wo_b
                // accumulation bound plus the operand term, at most W_BOUND_OPERANDS
                // elements of the wo_b input differing by one E4M3 code ulp each.
                const W_BOUND_OPERANDS: f64 = 2.0;
                let mixer = engine.deepseek_mixer.as_ref().context(runtime_missing)?;
                let (mut exempt, mut defect) = (0usize, 0usize);
                let mut first_defect: Option<(usize, f64, f64)> = None;
                for &element in &beyond {
                    let row = mixer.wo_b_row_host(s, 0, element)?;
                    let (act_codes, act_scales, w_codes, w_scales) =
                        (row.act_codes, row.act_scales, row.w_codes, row.w_scales);
                    let (mut sum_abs, mut operand) = (0.0f64, 0.0f64);
                    for (i, (&wc, &ac)) in w_codes.iter().zip(&act_codes).enumerate() {
                        let w = e4m3_value(wc) * e8m0_value(w_scales[i / 32]);
                        let a = e4m3_value(ac) * e8m0_value(act_scales[i / 32]);
                        let term = (w * a).abs();
                        sum_abs += term;
                        operand = operand.max(term);
                    }
                    let gamma_n = (act_codes.len() / 16) as f64 * f64::exp2(-24.0);
                    let bound = gamma_n * sum_abs + W_BOUND_OPERANDS * f64::exp2(-3.0) * operand;
                    let value = f64::from(attn_out[element].to_f32());
                    let slot = f64_to_bf16_bits(value);
                    let low = bf16_bits_to_f64(slot);
                    let high = bf16_bits_to_f64(slot.wrapping_add(1));
                    let below = bf16_bits_to_f64(slot.wrapping_sub(1));
                    let distance = (value - 0.5 * (below + low))
                        .abs()
                        .min((0.5 * (low + high) - value).abs());
                    if distance <= bound {
                        exempt += 1;
                    } else {
                        defect += 1;
                        first_defect.get_or_insert((
                            element,
                            value,
                            f64::from(want_attn[element].to_f32()),
                        ));
                    }
                }
                println!(
                    "LAYER0 attn_projection_bound pos={position} beyond={} exempt={exempt} defect={defect} first_defect={first_defect:?}",
                    beyond.len(),
                );
                attn_exempt += exempt;
                attn_defect += defect;
            }
        }
        let (attn_max, attn_rms) = profile("deepseek.profile.attn", &attn_out, want_attn)?;
        if position <= 20 {
            let count = (position + 1).min(window);
            let ids = engine
                .deepseek_mixer
                .as_ref()
                .context("DeepSeek-V4.1 mixer runtime is not bound")?
                .visible_slots_host(s, count)?;
            println!(
                "LAYER0 slots pos={position} count={count} first={:?} last={:?}",
                &ids[..count.min(4)],
                &ids[count.saturating_sub(4)..]
            );
        }

        if let Some(dir) = std::env::var_os("FF_DS41_LAYER0_DUMP_DIR") {
            let ring = engine.state.latent_ring(0)?;
            let (codes, scales) = (s.clone_dtoh(&ring.codes)?, s.clone_dtoh(&ring.scales)?);
            let mut raw = codes;
            raw.extend_from_slice(&scales);
            std::fs::write(
                PathBuf::from(dir).join(format!("engine-ring-{position:03}.bin")),
                raw,
            )?;
        }
        // Exact boundaries: the publisher's own rows on this recorded input, byte for byte.
        // 2026-10-28 dsflash, per 4d ruling 14:00:19Z: the values downstream of the score
        // dot are reported, not asserted; acceptance stays the frozen bands.
        let report = |name: &str, got: &[u8]| -> Result<()> {
            let path = reference_dir.join(format!("{name}-{position:03}.bin"));
            let want = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
            let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            println!(
                "LAYER0 report {name} pos={position} differing={differing} of {}",
                got.len()
            );
            Ok(())
        };
        let exact = |name: &str, got: &[u8]| -> Result<()> {
            let path = reference_dir.join(format!("{name}-{position:03}.bin"));
            let want = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
            ensure!(
                want.len() == got.len(),
                "{name} at {position} holds {} bytes; the engine holds {}",
                want.len(),
                got.len()
            );
            let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            println!(
                "LAYER0 exact {name} pos={position} differing={differing} of {}",
                got.len()
            );
            ensure!(
                differing == 0,
                "{name} at {position} differs on {differing} of {} bytes",
                got.len()
            );
            Ok(())
        };
        let encode = |row: &[bf16]| -> Vec<u8> {
            row.iter()
                .flat_map(|value| value.to_bits().to_le_bytes())
                .collect()
        };
        if position < SEED_POSITIONS {
            let normed_row: Vec<bf16> = s.clone_dtoh(&engine.work.n.slice(..HIDDEN))?;
            exact("publisher-xnorm", &encode(&normed_row))?;
            let mixer = engine
                .deepseek_mixer
                .as_ref()
                .context("DeepSeek-V4.1 mixer runtime is not bound")?;
            let (codes, scales) = mixer.activation_codes_host(s, 1, HIDDEN)?;
            exact("publisher-xcodes", &codes)?;
            exact("publisher-xscales", &scales)?;
            report("publisher-qr", &encode(&mixer.query_latent_host(s, 1)?))?;
            let (o_row, _) = mixer.attn_output_host(s, 1)?;
            report("publisher-o", &encode(&o_row))?;
            if position == 18 || position == 19 {
                let got: Vec<u8> = encode(&o_row);
                let want =
                    std::fs::read(reference_dir.join(format!("publisher-o-{position:03}.bin")))?;
                let per_head: Vec<usize> = (0..64)
                    .map(|head| {
                        let lo = head * 1024;
                        let hi = lo + 1024;
                        got[lo..hi]
                            .iter()
                            .zip(&want[lo..hi])
                            .filter(|(a, b)| a != b)
                            .count()
                    })
                    .collect();
                println!("LAYER0 o_heads pos={position} {:?}", per_head);
                let sgot: Vec<String> = (0..4)
                    .map(|d| format!("{:.6}", o_row[d].to_f32()))
                    .collect();
                let swant: Vec<String> = (0..4)
                    .map(|d| {
                        let lo = d * 2;
                        format!(
                            "{:.6}",
                            bf16::from_bits(u16::from_le_bytes([want[lo], want[lo + 1]])).to_f32()
                        )
                    })
                    .collect();
                println!("LAYER0 o_head0 pos={position} engine={sgot:?} recorded={swant:?}");
            }
        } else {
            println!(
                "LAYER0 exact skipped pos={position} reason=decode-shape: the reference rows are prefill rows"
            );
        }
        // Rule A (4d ruling 2026-10-28T18:43:08Z): with FF_DS41_LAYER0_ISOLATED_ATTN the
        // sublayer output is the publisher's recorded row, so the boundaries downstream of
        // attention judge our own arithmetic; the default run keeps the propagated numbers
        // as a diagnostic.
        if isolated_attn {
            s.memcpy_htod(want_attn, &mut engine.work.out.slice_mut(..HIDDEN))?;
            // 2026-10-29: rule A includes post/comb and all residual copies.
            let post: Vec<f32> = records.mixes[0].1
                [index * STREAM_COPIES..(index + 1) * STREAM_COPIES]
                .iter()
                .map(|&v| v as f32)
                .collect();
            let comb: Vec<f32> = records.mixes[0].2[index * STREAM_COPIES * STREAM_COPIES
                ..(index + 1) * STREAM_COPIES * STREAM_COPIES]
                .iter()
                .map(|&v| v as f32)
                .collect();
            let runtime = engine.hc.as_mut().context(runtime_missing)?;
            s.memcpy_htod(&input_row, &mut runtime.stream.slice_mut(..STREAM_WIDTH))?;
            s.memcpy_htod(&post, &mut runtime.mix_post.slice_mut(..STREAM_COPIES))?;
            s.memcpy_htod(
                &comb,
                &mut runtime.mix_comb.slice_mut(..STREAM_COPIES * STREAM_COPIES),
            )?;
        }
        engine.run_hc_stage(3, HcStage::Post, 0, step)?;
        let stream = s.clone_dtoh(&engine.hc.as_ref().context(runtime_missing)?.stream)?;
        let stream = stream[..STREAM_WIDTH].to_vec();
        let want_expand = &records.expand[0][index * STREAM_WIDTH..(index + 1) * STREAM_WIDTH];
        expand_margin.bf16s(position, &stream, want_expand, band("expand_attn", tf));
        let (expand_max, expand_rms) = profile("deepseek.profile.expand", &stream, want_expand)?;
        if let Some(dir) = std::env::var_os("FF_DS41_LAYER0_DUMP_DIR") {
            let raw: Vec<u8> = stream
                .iter()
                .flat_map(|value| value.to_bits().to_le_bytes())
                .collect();
            std::fs::write(
                PathBuf::from(dir).join(format!("engine-expand-{position:03}.bin")),
                raw,
            )?;
        }
        println!(
            "LAYER0 profile pos={position} collapse={collapse_max:.3e}/{collapse_rms:.3e} \
                 attn={attn_max:.3e}/{attn_rms:.3e} expand={expand_max:.3e}/{expand_rms:.3e}"
        );
        // The FFN HcPre consumes the engine's own expanded row, so its FP64
        // reference and its operand difference are read on the same row.
        let expand_differing = stream
            .iter()
            .zip(want_expand)
            .filter(|(got, want)| got.to_bits() != want.to_bits())
            .count();
        let expand_ulps = stream
            .iter()
            .zip(want_expand)
            .map(|(got, want)| {
                (i32::from(got.to_bits() as i16) - i32::from(want.to_bits() as i16)).unsigned_abs()
            })
            .max()
            .unwrap_or(0);
        println!(
            "LAYER0 expand_operand pos={position} differing={expand_differing} of {STREAM_WIDTH} max_ulp={expand_ulps}"
        );
        // 2026-10-29: rule A isolates FFN mixes/collapse from attention stores.
        let ffn_stream = if isolated_ffn {
            let pre: Vec<f32> = records.mixes[0].0
                [index * STREAM_COPIES..(index + 1) * STREAM_COPIES]
                .iter()
                .map(|&v| v as f32)
                .collect();
            let runtime = engine.hc.as_mut().context(runtime_missing)?;
            s.memcpy_htod(want_expand, &mut runtime.stream.slice_mut(..STREAM_WIDTH))?;
            s.memcpy_htod(
                &pre,
                &mut runtime
                    .attn_pre
                    .as_mut()
                    .context("mHC attention pre-mix missing")?
                    .slice_mut(..STREAM_COPIES),
            )?;
            want_expand
        } else {
            &stream
        };
        // Program stage 4 (HcPre): the FFN mixes and the collapse with the
        // attention's own pre-mix.
        engine.run_hc_stage(4, HcStage::Pre, 0, step)?;
        let runtime = engine.hc.as_ref().context(runtime_missing)?;
        let mix_pre: Vec<f32> = s.clone_dtoh(&runtime.mix_pre.slice(..STREAM_COPIES))?;
        let mix_post: Vec<f32> = s.clone_dtoh(&runtime.mix_post.slice(..STREAM_COPIES))?;
        let mix_comb: Vec<f32> =
            s.clone_dtoh(&runtime.mix_comb.slice(..STREAM_COPIES * STREAM_COPIES))?;
        let want = &records.mixes[1];
        let (pre_f64, post_f64) = hc_mixes_f64(ffn_stream, &hc_ffn_bytes, &params);
        let pre_rows = &want.0[index * STREAM_COPIES..(index + 1) * STREAM_COPIES];
        let post_rows = &want.1[index * STREAM_COPIES..(index + 1) * STREAM_COPIES];
        ffn_pre.f64s(position, &mix_pre, pre_rows, band("ffn_pre", tf));
        ffn_post.f64s(position, &mix_post, post_rows, band("ffn_post", tf));
        ffn_comb.f64s(
            position,
            &mix_comb,
            &want.2[index * STREAM_COPIES * STREAM_COPIES
                ..(index + 1) * STREAM_COPIES * STREAM_COPIES],
            band("ffn_comb", tf),
        );
        hc_diag(
            "ffn_pre",
            position,
            &mix_pre,
            pre_rows,
            &pre_f64,
            band("ffn_pre", tf),
        );
        hc_diag(
            "ffn_post",
            position,
            &mix_post,
            post_rows,
            &post_f64,
            band("ffn_post", tf),
        );
        let x: Vec<bf16> = s.clone_dtoh(&engine.work.x.slice(..HIDDEN))?;
        let want_collapse_ffn = &records.collapse[1][index * HIDDEN..(index + 1) * HIDDEN];
        collapse_margin.bf16s(position, &x, want_collapse_ffn, band("collapse_ffn", tf));
        let (collapse_ffn_max, collapse_ffn_rms) =
            profile("deepseek.profile.collapse_ffn", &x, want_collapse_ffn)?;
        engine.run_operator(Operator::PostNorm, 0, step, &mut None)?;
        engine.run_ffn(0, step, &mut None)?;
        // MoE instrument (4d plan 2026-10-28T19:08:31Z): router logits, chosen ids, applied
        // combine weights, per-choice expert outputs and the shared row.
        if let Some(dir) = std::env::var_os("FF_DS41_LAYER0_DUMP_DIR") {
            let dir = PathBuf::from(dir);
            let stage = engine
                .deepseek_ffn
                .as_ref()
                .context(runtime_missing)?
                .stage_buffers();
            let logits: Vec<f32> = s.clone_dtoh(&stage.logits.slice(..FF_EXPERTS))?;
            let ids: Vec<i32> = s.clone_dtoh(&stage.ids.slice(..FF_TOP_K))?;
            let weights: Vec<f32> = s.clone_dtoh(&stage.route_weights.slice(..FF_TOP_K))?;
            let contributions: Vec<bf16> =
                s.clone_dtoh(&stage.contributions.slice(..FF_TOP_K * HIDDEN))?;
            let shared: Vec<bf16> = s.clone_dtoh(&stage.shared_out.slice(..HIDDEN))?;
            let bits = |row: &[bf16]| -> Vec<u8> {
                row.iter()
                    .flat_map(|value| value.to_bits().to_le_bytes())
                    .collect()
            };
            std::fs::write(
                dir.join(format!("engine-moe-logits-{position:03}.bin")),
                logits
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )?;
            std::fs::write(
                dir.join(format!("engine-moe-ids-{position:03}.bin")),
                ids.iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )?;
            std::fs::write(
                dir.join(format!("engine-moe-weights-{position:03}.bin")),
                weights
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )?;
            std::fs::write(
                dir.join(format!("engine-moe-contrib-{position:03}.bin")),
                bits(&contributions),
            )?;
            std::fs::write(
                dir.join(format!("engine-moe-shared-{position:03}.bin")),
                bits(&shared),
            )?;
        }
        let ffn_out: Vec<bf16> = s.clone_dtoh(&engine.work.out.slice(..HIDDEN))?;
        let want_ffn = &records.ffn[0][index * HIDDEN..(index + 1) * HIDDEN];
        ffn_margin.bf16s(position, &ffn_out, want_ffn, band("ffn", tf));
        let (ffn_max, ffn_rms) = profile("deepseek.profile.ffn", &ffn_out, want_ffn)?;
        // Rule A applied to the FFN chain (4d rulings 2026-10-28T21:19:49Z and 21:24:59Z): an
        // isolated boundary takes ALL its upstream operands from the record. The publisher's
        // recorded FFN row is the sublayer output, and the recorded post/comb are the mix
        // coefficients, so `final_stream` is judged on hc_post's own arithmetic.
        if isolated_ffn {
            let want_ffn_row = &records.ffn[0][index * HIDDEN..(index + 1) * HIDDEN];
            s.memcpy_htod(want_ffn_row, &mut engine.work.out.slice_mut(..HIDDEN))?;
            let mixes = &records.mixes[1];
            let post: Vec<f32> = mixes.1[index * STREAM_COPIES..(index + 1) * STREAM_COPIES]
                .iter()
                .map(|&v| v as f32)
                .collect();
            let comb: Vec<f32> = mixes.2[index * STREAM_COPIES * STREAM_COPIES
                ..(index + 1) * STREAM_COPIES * STREAM_COPIES]
                .iter()
                .map(|&v| v as f32)
                .collect();
            let runtime = engine.hc.as_mut().context(runtime_missing)?;
            // The residual copies are the record's expanded attention stream.
            s.memcpy_htod(
                &records.expand[0][index * STREAM_WIDTH..(index + 1) * STREAM_WIDTH],
                &mut runtime.stream.slice_mut(..STREAM_WIDTH),
            )?;
            s.memcpy_htod(&post, &mut runtime.mix_post.slice_mut(..STREAM_COPIES))?;
            s.memcpy_htod(
                &comb,
                &mut runtime.mix_comb.slice_mut(..STREAM_COPIES * STREAM_COPIES),
            )?;
        }
        // Isolated-operand check (4d ruling 2026-10-28T21:24:59Z): the stage-7 launch must
        // see the record's coefficients and residual, or the injection point is wrong.
        if isolated_ffn {
            let runtime = engine.hc.as_ref().context(runtime_missing)?;
            let post_dev: Vec<f32> = s.clone_dtoh(&runtime.mix_post.slice(..STREAM_COPIES))?;
            let comb_dev: Vec<f32> =
                s.clone_dtoh(&runtime.mix_comb.slice(..STREAM_COPIES * STREAM_COPIES))?;
            let residual_dev: Vec<bf16> = s.clone_dtoh(&runtime.stream.slice(..STREAM_WIDTH))?;
            let want = &records.mixes[1];
            let post_diff = post_dev
                .iter()
                .zip(&want.1[index * STREAM_COPIES..(index + 1) * STREAM_COPIES])
                .filter(|(got, want)| f64::from(**got) != **want)
                .count();
            let comb_diff = comb_dev
                .iter()
                .zip(
                    &want.2[index * STREAM_COPIES * STREAM_COPIES
                        ..(index + 1) * STREAM_COPIES * STREAM_COPIES],
                )
                .filter(|(got, want)| f64::from(**got) != **want)
                .count();
            let residual_diff = residual_dev
                .iter()
                .zip(&records.expand[0][index * STREAM_WIDTH..(index + 1) * STREAM_WIDTH])
                .filter(|(got, want)| *got != *want)
                .count();
            println!(
                "LAYER0 isolated_operands pos={position} post_diff={post_diff} comb_diff={comb_diff} residual_diff={residual_diff}"
            );
        }
        engine.run_hc_stage(7, HcStage::Post, 0, step)?;
        let final_row = s.clone_dtoh(&engine.hc.as_ref().context(runtime_missing)?.stream)?;
        let final_row = final_row[..STREAM_WIDTH].to_vec();
        let want_final = &records.expand[1][index * STREAM_WIDTH..(index + 1) * STREAM_WIDTH];
        final_stream.bf16s(position, &final_row, want_final, band("expand_ffn", tf));
        let (final_max, final_rms) = profile("deepseek.profile.final", &final_row, want_final)?;
        println!(
            "LAYER0 profile_ffn pos={position} collapse={collapse_ffn_max:.3e}/{collapse_ffn_rms:.3e} \
                 ffn={ffn_max:.3e}/{ffn_rms:.3e} final={final_max:.3e}/{final_rms:.3e}"
        );
        let carried: Vec<f32> = s.clone_dtoh(
            &engine
                .hc
                .as_ref()
                .context(runtime_missing)?
                .carry
                .as_ref()
                .context(carry_missing)?
                .slice(..STREAM_COPIES),
        )?;
        carried_margin.f64s(
            position,
            &carried,
            &records.mixes[1].0[index * STREAM_COPIES..(index + 1) * STREAM_COPIES],
            band("carried_pre", tf),
        );
        if position == 1 {
            // Perturbed-code control: one ring code byte moved must change the attention
            // output, or the injection is not reaching the kernel. Runs after this
            // position's comparisons: it rewrites ring slot 0 and work.out.
            let mut codes = vec![0u8; window * geometry.head_dim];
            let mut scales = vec![0u8; (window * geometry.head_dim) / 32];
            for pos in 0..1usize {
                let slot = pos % window;
                codes[slot * geometry.head_dim..(slot + 1) * geometry.head_dim]
                    .copy_from_slice(&seed_k_codes[pos]);
                scales[slot * (geometry.head_dim / 32)..(slot + 1) * (geometry.head_dim / 32)]
                    .copy_from_slice(&seed_k_scales[pos]);
            }
            let slot = 0usize;
            codes[slot * geometry.head_dim] = codes[slot * geometry.head_dim].wrapping_add(1);
            let ring = engine.state.latent_ring_mut(0)?;
            s.memcpy_htod(&codes, &mut ring.codes)?;
            s.memcpy_htod(&scales, &mut ring.scales)?;
            engine.run_mixer(mixer_kind, 0, step, &mut None)?;
            let perturbed: Vec<bf16> = s.clone_dtoh(&engine.work.out.slice(..HIDDEN))?;
            let moved = perturbed
                .iter()
                .zip(&attn_out)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            println!("LAYER0 inject_control pos=1 moved={moved} of {HIDDEN}");
            ensure!(
                moved > 0,
                "perturbed ring code did not move the attention output: the injection is not reaching the kernel",
            );
        }
    }
    ensure!(
        control_beyond > 0,
        "attention-own pre-mix control does not discriminate: {control_beyond} of {control_compared} collapse elements beyond tolerance",
    );
    // Planted wrong-slot control at the fully teacher-forced decode
    // position (the mixer-gate teeth): a foreign row lands in ring slot 5
    // (position 5's K, visible in the 128-wide window at position 129;
    // the step itself writes slot 129 % 128 = 1). Stages 0-1 re-run on
    // the re-injected stream row and carry reproduce x and n
    // bit-exactly, the mixer rewrites its own slot identically, and the
    // planted slot must move the attention output beyond the tolerance.
    let wrong_slot_beyond;
    let wrong_carried_beyond;
    {
        let decode_stream = decode_steps.stream.clone();
        let decode_carried: Vec<f32> = decode_steps
            .carried
            .as_ref()
            .context("input decode record carries no carried_pre_mix recording")?
            .iter()
            .map(|&value| value as f32)
            .collect();
        let mut replay_decode = |ring_plant: Option<(usize, u8, u8)>,
                                 carry: &[f32]|
         -> Result<Vec<bf16>> {
            engine.prepare_step(step)?;
            engine.position = SEED_POSITIONS;
            engine
                .state
                .set_sequence(s, SEED_POSITIONS as u32, 1, engine.workspace_rows as u32)?;
            inject_ring!(SEED_POSITIONS);
            if let Some((control_slot, code, scale)) = ring_plant {
                let nblocks = geometry.head_dim / 32;
                let (mut codes_host, mut scales_host) = {
                    let ring = engine.state.latent_ring(0)?;
                    (s.clone_dtoh(&ring.codes)?, s.clone_dtoh(&ring.scales)?)
                };
                for d in 0..geometry.head_dim {
                    codes_host[control_slot * geometry.head_dim + d] = code;
                }
                for block in 0..nblocks {
                    scales_host[control_slot * nblocks + block] = scale;
                }
                let ring = engine.state.latent_ring_mut(0)?;
                s.memcpy_htod(&codes_host, &mut ring.codes)?;
                s.memcpy_htod(&scales_host, &mut ring.scales)?;
            }
            s.memcpy_htod(
                &decode_stream,
                &mut engine
                    .hc
                    .as_mut()
                    .context(runtime_missing)?
                    .stream
                    .slice_mut(..STREAM_WIDTH),
            )?;
            s.memcpy_htod(
                carry,
                &mut engine
                    .hc
                    .as_mut()
                    .context(runtime_missing)?
                    .carry
                    .as_mut()
                    .context(carry_missing)?
                    .slice_mut(..STREAM_COPIES),
            )?;
            engine.run_hc_stage(0, HcStage::Pre, 0, step)?;
            engine.run_operator(Operator::Norm, 0, step, &mut None)?;
            engine.run_mixer(mixer_kind, 0, step, &mut None)?;
            s.clone_dtoh(&engine.work.out.slice(..HIDDEN))
                .context("DeepSeek device readback")
        };
        let clean_attn = replay_decode(None, &decode_carried)?;
        let planted_attn = replay_decode(Some((5, 0x7Eu8, 0x89u8)), &decode_carried)?;
        wrong_slot_beyond = planted_attn
            .iter()
            .zip(&clean_attn)
            .zip(&decode_steps.attn[0])
            .filter(|((got, clean), reference)| {
                (f64::from(got.to_f32()) - f64::from(clean.to_f32())).abs() > band("attn", 8)
                    && (f64::from(got.to_f32()) - f64::from(reference.to_f32())).abs()
                        > band("attn", 8)
            })
            .count();
        // Wrong-carried-state control (ruling (4)): the negated publisher
        // carry must move the collapse beyond the frozen bound; the carry
        // enters hc_pre linearly with the stream copies.
        let negated: Vec<f32> = decode_carried.iter().map(|value| -value).collect();
        engine.prepare_step(step)?;
        engine.position = SEED_POSITIONS;
        engine
            .state
            .set_sequence(s, SEED_POSITIONS as u32, 1, engine.workspace_rows as u32)?;
        inject_ring!(SEED_POSITIONS);
        s.memcpy_htod(
            &decode_stream,
            &mut engine
                .hc
                .as_mut()
                .context(runtime_missing)?
                .stream
                .slice_mut(..STREAM_WIDTH),
        )?;
        s.memcpy_htod(
            &negated,
            &mut engine
                .hc
                .as_mut()
                .context(runtime_missing)?
                .carry
                .as_mut()
                .context(carry_missing)?
                .slice_mut(..STREAM_COPIES),
        )?;
        engine.run_hc_stage(0, HcStage::Pre, 0, step)?;
        let control_x: Vec<bf16> = s.clone_dtoh(&engine.work.x.slice(..HIDDEN))?;
        wrong_carried_beyond = control_x
            .iter()
            .zip(&decode_steps.collapse[0])
            .filter(|(got, want)| {
                (f64::from(got.to_f32()) - f64::from(want.to_f32())).abs()
                    > band("collapse_attn", 8)
            })
            .count();
    }
    ensure!(
        wrong_slot_beyond > 0,
        "planted wrong-slot ring control escaped ({wrong_slot_beyond} of {HIDDEN} attention elements beyond tolerance)",
    );
    ensure!(
        wrong_carried_beyond > 0,
        "wrong-carried-state control escaped ({wrong_carried_beyond} of {HIDDEN} collapse elements beyond tolerance)",
    );
    let margins = [
        &attn_pre,
        &attn_post,
        &attn_comb,
        &ffn_pre,
        &ffn_post,
        &ffn_comb,
        &collapse_margin,
        &attn_margin,
        &expand_margin,
        &ffn_margin,
        &final_stream,
        &carried_margin,
    ];
    let informational = [&info_collapse, &info_attn, &info_ffn, &info_final];
    // Per-boundary statistics print before the asserts: a failing run
    // still carries the full spread for the threshold freeze.
    for margin in &margins {
        println!(
            "LAYER0 boundary={} compared={} beyond={} max_abs={:.3e} rule={}",
            margin.name, margin.compared, margin.beyond, margin.max_abs, margin.rule,
        );
    }
    for margin in &informational {
        println!(
            "LAYER0 informational={} compared={} max_abs={:.3e}",
            margin.name, margin.compared, margin.max_abs,
        );
    }
    println!(
        "LAYER0 layer=0 run=input steps={} copies={STREAM_COPIES} hidden={HIDDEN} window={} pattern_mismatches={pattern_mismatches} fixture_control_differing_elements={differing}",
        SEED_POSITIONS + DECODE_POSITIONS,
        window,
    );
    // Gate implementation note 2026-10-28T21:19:49Z (4d ruling): rule A also covers the
    // final expand. `final_stream` is judged with the publisher's recorded FFN row injected
    // (FF_DS41_LAYER0_ISOLATED_FFN), where hc_post is bit-replayed and the boundary must hold
    // on its own; the propagated number without the injection is a diagnostic. The FFN row
    // itself is judged at the `ffn` boundary.
    // Gate implementation note 2026-10-28T18:43:08Z (4d ruling, applying the F6 rules).
    // Rule A: the boundaries downstream of attention are judged on the publisher's recorded
    // attention row (FF_DS41_LAYER0_ISOLATED_ATTN, F6 rule A); the propagated numbers stay a
    // diagnostic. Rule B: an attention element beyond its band is exempt only when a P_j of
    // that head lies within the score-dot analytic bound of a BF16 rounding boundary, proven
    // per element in the attn_near_tie line. Every other beyond element is a defect.
    for margin in &margins {
        if margin.name == "attn" {
            ensure!(
                margin.beyond == attn_exempt,
                "attention boundary holds {} of {} elements beyond tolerance but only {} carry a BF16 near-tie proof",
                margin.beyond,
                margin.compared,
                attn_exempt,
            );
            continue;
        }
        ensure!(
            margin.beyond == 0,
            "boundary {} holds {} of {} compared elements beyond tolerance, first {:?}",
            margin.name,
            margin.beyond,
            margin.compared,
            margin.first,
        );
    }
    ensure!(
        attn_defect == 0,
        "attention boundary holds {attn_defect} elements beyond tolerance with no BF16 near-tie proof (exempt {attn_exempt})",
    );
    println!(
        "PASS d1_layer0_matches_model_definition mode={} boundaries={} tf_positions={} attn_exempt={} attn_defect={} attention_own_control_beyond={}/{} wrong_slot_control_beyond={}/{} wrong_carried_control_beyond={}/{}",
        if isolated_attn {
            "isolated-attn"
        } else {
            "propagated"
        },
        margins.len(),
        TF_POSITIONS.len(),
        attn_exempt,
        attn_defect,
        control_beyond,
        control_compared,
        wrong_slot_beyond,
        HIDDEN,
        wrong_carried_beyond,
        HIDDEN,
    );
    drop(engine);
    let _ = std::fs::remove_dir_all(&runtime_dir);
    Ok(())
}

const ADMIT_PREFILL: usize = 536;
const ADMIT_STEPS: usize = 64;
const ADMIT_DOMAIN2_SHA: &str = "a644644c43749c97f885e84c72e13fab789e047892cd7b8953d33bbd1285b79a";
const ADMIT_F6_SHA: &str = "415cef2b082e6799de008c505e282a8b253984330a244fa4e74e736377908eba";

fn admit_d1_tokens(path: &std::path::Path, sha: &str) -> Result<Vec<u32>> {
    use sha2::{Digest, Sha256};
    let bytes = std::fs::read(path)?;
    ensure!(
        format!("{:x}", Sha256::digest(&bytes)) == sha,
        "Runner FAIL frozen token integrity"
    );
    let ids: Vec<u32> = serde_json::from_slice(&bytes)?;
    ensure!(
        ids.len() == ADMIT_PREFILL + ADMIT_STEPS && ids.iter().all(|&id| id < 129280),
        "Runner FAIL census token shape len={}",
        ids.len()
    );
    Ok(ids)
}

fn admit_d1_engine() -> Result<Engine> {
    ensure!(
        std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window required"
    );
    let model = PathBuf::from(std::env::var_os("F3_MODEL").context("F3_MODEL missing")?);
    let settings = crate::backend::Settings {
        tree_builder: crate::backend::TreeBuilder::Waves,
        spec_budget: crate::backend::SpecBudget::Chain,
        spec_graph: false,
        draft_model: None,
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::kv::KvFormat::Bf16,
        runtime_dir: Some(PathBuf::from(
            std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("runtime missing")?,
        )),
    };
    crate::experts::plan::FORCED_WAVES.set(None);
    crate::experts::plan::pin_host_blocks(Some(2279));
    let loaded = Engine::load(&model, 0, 640, None, settings);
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
        geometry.layers == 40
            && geometry.experts == 384
            && geometry.top_k == 6
            && engine.config.num_hidden_layers == 40
            && engine.config.vocab_size == 129280
            && engine.deepseek_ffn.as_ref().is_some_and(|ffn| ffn.tiered)
            && budget.host_blocks == 2279
            && budget.slots_total() == 624
            && resident == 13
            && budget.prefill_staging_slots == 48
            && !budget.pinned
            && budget.slot_bytes() == 18_800_640,
        "Runner FAIL live budget host_blocks={} gpu_slots={} resident={resident} pool={} pinned={} slot_bytes={}",
        budget.host_blocks,
        budget.slots_total(),
        budget.prefill_staging_slots,
        budget.pinned,
        budget.slot_bytes()
    );
    Ok(engine)
}

use crate::test_support::admit_logit_bits;

use crate::test_support::admit_same_bits;

fn admit_d1_prompt(engine: &mut Engine, tokens: &[u32], prompt: &str) -> Result<()> {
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
    let grouped = super::super::moe::group_route_stamps(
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
    crate::experts::runtime::assert_frozen_admit(prompt, &replay)?;
    let copies = engine
        .moe_slots
        .as_ref()
        .context("native slots missing")?
        .admit_copies();
    ensure!(copies > 0, "DEFECT streamed admission copied nothing");
    println!(
        "PASS ADMIT_ON_MISS prompt={prompt} gpu={} host={} file={} admissions={} copy_bytes={} file_bytes={} file_per_token={} max_layer_admits={} live_copies={copies}",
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
#[ignore = "official DeepSeek weights; FF_DS41_GPU_WINDOW=granted, F3_MODEL, FLYINGFISH_RUNTIME_DIR, D1_CENSUS_DOMAIN2, D1_CENSUS_F6"]
fn deepseek_admit_on_miss_gpu() -> Result<()> {
    let domain2 = admit_d1_tokens(
        &PathBuf::from(std::env::var_os("D1_CENSUS_DOMAIN2").context("domain2 tokens missing")?),
        ADMIT_DOMAIN2_SHA,
    )?;
    let f6 = admit_d1_tokens(
        &PathBuf::from(std::env::var_os("D1_CENSUS_F6").context("f6 tokens missing")?),
        ADMIT_F6_SHA,
    )?;
    for (prompt, tokens) in [("domain2", &domain2), ("f6", &f6)] {
        let mut engine = admit_d1_engine()?;
        admit_d1_prompt(&mut engine, tokens, prompt)?;
    }
    println!("PASS ADMIT_ON_MISS model=deepseek prompts=2 host_blocks=2279 gpu_slots=624");
    Ok(())
}
