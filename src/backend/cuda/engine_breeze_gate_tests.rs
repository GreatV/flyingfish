use super::{
    BOOKS, CODE_MAX, FRAME_SAMPLES, MAX_FRAMES, check_codes, check_codes_for, slide_keeps,
};
use anyhow::{Context, Result, bail, ensure};
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

const SHORT_MAX: f64 = f64::from_bits(0x3f5220e000000000);
const SHORT_RMSE: f64 = f64::from_bits(0x3f2532090a48e54f);
const SYN_MAX: f64 = f64::from_bits(0x3f88683c00000000);
const SYN_RMSE: f64 = f64::from_bits(0x3f3cc9433704f29f);
const REAL_MAX: f64 = f64::from_bits(0x3f447a6000000000);
const REAL_RMSE: f64 = f64::from_bits(0x3f045a02280fdf2d);
const EN_MAX: f64 = f64::from_bits(0x3f696c0000000000);
const EN_RMSE: f64 = f64::from_bits(0x3f23faa28f7ccccc);
const ZH_MAX: f64 = f64::from_bits(0x3f570e6000000000);
const ZH_RMSE: f64 = f64::from_bits(0x3f162a4e3d528632);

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

fn difference(actual: &[f32], expected: &[f32]) -> Result<(f64, f64)> {
    crate::verify::max_abs_rmse("breeze_tok.difference", actual, expected)
}

fn emit(
    name: &str,
    plant: &str,
    detect: &str,
    max_abs: f64,
    rmse: f64,
    tau: (f64, f64),
    status: GateStatus,
) {
    let (tau_max, tau_rmse) = tau;
    let bar_max = 10.0 * tau_max;
    let bar_rmse = 10.0 * tau_rmse;
    println!(
        "METRIC tensor={name} plant={plant} bar_source=cells.{name}.tau max_abs={max_abs:?} rmse={rmse:?} tau_max_abs={tau_max:?} tau_rmse={tau_rmse:?} bar_max_abs={bar_max:?} bar_rmse={bar_rmse:?} detect={detect} status={}",
        status.label()
    );
}

fn score_nominal(
    name: &str,
    actual: &[f32],
    expected: &[f32],
    tau_max: f64,
    tau_rmse: f64,
) -> Result<GateStatus> {
    let (max_abs, rmse) = difference(actual, expected)?;
    let status = if max_abs <= tau_max && rmse <= tau_rmse {
        GateStatus::Pass
    } else {
        GateStatus::Defect
    };
    emit(
        name,
        "nominal",
        "nominal",
        max_abs,
        rmse,
        (tau_max, tau_rmse),
        status,
    );
    Ok(status)
}

fn score_control(
    name: &str,
    actual: &[f32],
    nominal: &[f32],
    tau_max: f64,
    tau_rmse: f64,
) -> Result<GateStatus> {
    let (max_abs, rmse) = difference(actual, nominal)?;
    let status = if max_abs >= 10.0 * tau_max && rmse >= 10.0 * tau_rmse {
        GateStatus::Pass
    } else {
        GateStatus::ProtocolFail
    };
    emit(
        name,
        "control",
        "both",
        max_abs,
        rmse,
        (tau_max, tau_rmse),
        status,
    );
    Ok(status)
}

fn measure_prefix(
    name: &str,
    planted: &[f32],
    reference: &[f32],
    tau_max: f64,
    tau_rmse: f64,
) -> Result<()> {
    ensure!(
        planted.len() >= FRAME_SAMPLES && reference.len() >= FRAME_SAMPLES,
        "Runner FAIL causal length"
    );
    let (max_abs, rmse) = difference(&planted[..FRAME_SAMPLES], &reference[..FRAME_SAMPLES])?;
    let bar_max = 10.0 * tau_max;
    let bar_rmse = 10.0 * tau_rmse;
    println!(
        "MEASURE tensor={name} plant=causal_ref bar_source=cells.{name}.tau max_abs={max_abs:?} rmse={rmse:?} tau_max_abs={tau_max:?} tau_rmse={tau_rmse:?} bar_max_abs={bar_max:?} bar_rmse={bar_rmse:?} detect=prefix status=UNSCORED"
    );
    Ok(())
}

fn measure_frame0(name: &str, actual: &[f32], reference: &[f32]) -> Result<()> {
    ensure!(
        actual.len() >= FRAME_SAMPLES && reference.len() >= FRAME_SAMPLES,
        "Runner FAIL frame0 length"
    );
    let (max_abs, rmse) = difference(&actual[..FRAME_SAMPLES], &reference[..FRAME_SAMPLES])?;
    println!(
        "MEASURE tensor={name} plant=frame0 bar_source=unscored max_abs={max_abs:?} rmse={rmse:?} status=UNSCORED"
    );
    Ok(())
}

fn score_causal(name: &str, planted: &[f32], unplanted: &[f32]) -> Result<GateStatus> {
    ensure!(
        planted.len() >= FRAME_SAMPLES && unplanted.len() >= FRAME_SAMPLES,
        "Runner FAIL causal length"
    );
    let got = &planted[..FRAME_SAMPLES];
    let base = &unplanted[..FRAME_SAMPLES];
    let (max_abs, rmse) = difference(got, base)?;
    let status = if same_bytes(got, base) && max_abs == 0.0 {
        GateStatus::Pass
    } else {
        GateStatus::ProtocolFail
    };
    println!(
        "METRIC tensor={name} plant=causal bar_source=bit_identity max_abs={max_abs:?} rmse={rmse:?} tau_max_abs=0 tau_rmse=0 bar_max_abs=0 bar_rmse=0 detect=prefix status={}",
        status.label()
    );
    Ok(status)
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

fn same_bytes(left: &[f32], right: &[f32]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(a, b)| a.to_bits() == b.to_bits())
}

fn env_file(name: &str) -> Result<PathBuf> {
    let value = std::env::var(name).with_context(|| format!("missing {name}"))?;
    let path = PathBuf::from(value);
    ensure!(path.is_file(), "{name} is not a file");
    Ok(path)
}

fn lock_cell(
    floors: &Value,
    name: &str,
    samples: u64,
    frames: u64,
    max_bits: u64,
    rmse_bits: u64,
) -> Result<(f64, f64)> {
    ensure!(
        floors["cells"][name]["samples"].as_u64() == Some(samples),
        "{name} samples"
    );
    ensure!(
        floors["cells"][name]["frames"].as_u64() == Some(frames),
        "{name} frames"
    );
    let max_abs = floors["cells"][name]["tau"]["max_abs"]
        .as_f64()
        .with_context(|| format!("missing {name} max_abs"))?;
    let rmse = floors["cells"][name]["tau"]["rmse"]
        .as_f64()
        .with_context(|| format!("missing {name} rmse"))?;
    ensure!(max_abs.to_bits() == max_bits, "{name} max_abs bits");
    ensure!(rmse.to_bits() == rmse_bits, "{name} rmse bits");
    Ok((max_abs, rmse))
}

fn host_f32(path: &std::path::Path, key: &str, len: usize) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).context("reference wav")?;
    let st = SafeTensors::deserialize(&bytes).context("reference wav")?;
    let view = st.tensor(key).with_context(|| format!("missing {key}"))?;
    ensure!(view.dtype() == Dtype::F32, "{key} dtype");
    ensure!(view.shape() == [len], "{key} shape");
    let (chunks, rest) = view.data().as_chunks::<4>();
    ensure!(rest.is_empty() && chunks.len() == len, "{key} bytes");
    let mut values = Vec::with_capacity(len);
    for chunk in chunks {
        let value = f32::from_le_bytes(*chunk);
        ensure!(value.is_finite(), "Runner FAIL non-finite reference {key}");
        values.push(value);
    }
    Ok(values)
}

fn host_codes(path: &std::path::Path, frames: usize) -> Result<Vec<i32>> {
    let bytes = std::fs::read(path).context("codes")?;
    let st = SafeTensors::deserialize(&bytes).context("codes")?;
    let view = st.tensor("stored_codes").context("missing stored_codes")?;
    ensure!(view.dtype() == Dtype::I32, "stored_codes dtype");
    ensure!(view.shape() == [frames, BOOKS], "stored_codes shape");
    let (chunks, rest) = view.data().as_chunks::<4>();
    ensure!(
        rest.is_empty() && chunks.len() == frames * BOOKS,
        "stored_codes bytes"
    );
    let codes: Vec<i32> = chunks
        .iter()
        .map(|chunk| i32::from_le_bytes(*chunk))
        .collect();
    check_codes(&codes)?;
    Ok(codes)
}

fn synthetic(frames: usize) -> Vec<i32> {
    let mut codes = Vec::with_capacity(frames * BOOKS);
    for frame in 0..frames {
        for book in 0..BOOKS {
            let value = (frame * 17 + book * 13 + 3) % 2047;
            codes.push(i32::try_from(value).expect("synthetic code"));
        }
    }
    codes
}

fn plant(codes: &[i32], frame: usize) -> Result<Vec<i32>> {
    let mut out = codes.to_vec();
    let index = frame * BOOKS;
    let next = out[index].checked_add(1).context("plant code")?;
    ensure!(next <= CODE_MAX, "plant code");
    out[index] = next;
    Ok(out)
}

struct Decoded {
    samples: Vec<f32>,
    launches: u64,
}

fn decoded(tok: &mut super::Tokenizer, codes: &[i32], expect: usize) -> Result<Decoded> {
    let samples = tok.decode(codes)?;
    ensure!(samples.len() == expect, "Runner FAIL waveform length");
    Ok(Decoded {
        samples,
        launches: tok.launches(),
    })
}

#[test]
#[ignore = "requires an admitted CUDA device"]
fn split_codebooks_preserve_fp32_order_and_bounds() -> Result<()> {
    use super::{CODE_DIM, CODEC_MAX_FRAMES, Device, PushKernelArg, VOCAB, cubin, dev, ops};

    let device = Device::new(0)?;
    let stream = &device.stream;
    let kernel =
        cubin::module(&device.ctx, "embed")?.load_function("embed_codebooks_split_sum_f32")?;
    let value = |book: usize, id: usize, channel: usize| -> f32 {
        if channel == 0 && book != 0 {
            return match book {
                1 => 1.0e20,
                2 => -1.0e20,
                3 => 1.0,
                _ => 0.0,
            };
        }
        ((book * 71 + id * 17 + channel * 11) % 65521) as f32
    };
    let mut tables = Vec::new();
    for book in 0..BOOKS {
        let entries: Vec<_> = (0..VOCAB as usize * CODE_DIM)
            .map(|i| value(book, i / CODE_DIM, i % CODE_DIM))
            .collect();
        tables.push(stream.clone_htod(&entries)?);
    }
    let addresses: Vec<_> = tables.iter().map(|t| dev(t, stream)).collect();
    let pointers = stream.clone_htod(&addresses)?;
    let mut codes = synthetic(CODEC_MAX_FRAMES);
    codes[0] = 0;
    codes[1] = CODE_MAX;
    let ids = stream.clone_htod(&codes)?;
    let guard = -12345.0f32;
    for rows in [CODEC_MAX_FRAMES, 1, 80] {
        let n = rows * CODE_DIM;
        let mut first = stream.clone_htod(&vec![guard; n + 2])?;
        let mut rest = stream.clone_htod(&vec![guard; n + 2])?;
        unsafe {
            stream
                .launch_builder(&kernel)
                .arg(&pointers)
                .arg(&ids)
                .arg(&mut first.slice_mut(1..=n))
                .arg(&mut rest.slice_mut(1..=n))
                .arg(&(rows as u32))
                .arg(&(BOOKS as u32))
                .arg(&(VOCAB as u32))
                .arg(&(CODE_DIM as u32))
                .launch(ops::grid(rows, 256))?;
        }
        let first = stream.clone_dtoh(&first)?;
        let rest = stream.clone_dtoh(&rest)?;
        assert_eq!([first[0], first[n + 1], rest[0], rest[n + 1]], [guard; 4]);
        for (row, frame) in codes.as_chunks::<BOOKS>().0.iter().take(rows).enumerate() {
            for channel in 0..CODE_DIM {
                let i = 1 + row * CODE_DIM + channel;
                let semantic = value(0, frame[0] as usize, channel);
                let mut sum = value(1, frame[1] as usize, channel);
                for (book, &id) in frame.iter().enumerate().skip(2) {
                    sum += value(book, id as usize, channel);
                }
                assert_eq!(first[i].to_bits(), semantic.to_bits());
                assert_eq!(rest[i].to_bits(), sum.to_bits());
            }
        }
        let reassociated = value(1, 0, 0) + (value(2, 0, 0) + value(3, 0, 0));
        assert_ne!(rest[1], reassociated);
    }
    Ok(())
}

#[test]
#[ignore = "requires an admitted CUDA device and tokenizer weights"]
fn convnext_rejects_short_expansion_before_launch() -> Result<()> {
    let device = super::super::Device::new(0)?;
    let mut tok = super::Tokenizer::load_for_frames(&env_file("N8_M2_WEIGHTS")?, &device, 1)?;
    let rows = 4;
    tok.work.c = tok
        .stream
        .alloc_zeros::<f32>(rows * super::LATENT * 4 - 1)?;
    let mut count = 0;
    let mut op = super::Op {
        stream: &tok.stream,
        blas: &tok.blas,
        kernels: &tok.kernels,
        attention: &tok.attention,
        count: &mut count,
    };
    let result = super::convnext(&mut op, &tok.nexts[1], &tok.work, rows as i32);
    assert!(result.is_err(), "short expansion was accepted");
    assert_eq!(count, 0);
    Ok(())
}

#[test]
fn codes_reject_out_of_range_and_bad_length() -> Result<()> {
    let mut row = vec![0i32; BOOKS];
    check_codes(&row)?;
    row[0] = CODE_MAX;
    check_codes(&row)?;
    row[3] = CODE_MAX + 1;
    ensure!(check_codes(&row).is_err(), "code 2048");
    row[3] = -1;
    ensure!(check_codes(&row).is_err(), "code -1");
    ensure!(check_codes(&[]).is_err(), "empty codes");
    ensure!(check_codes(&[0i32; BOOKS - 1]).is_err(), "short codes");
    let cap = vec![0i32; MAX_FRAMES * BOOKS];
    ensure!(check_codes(&cap)? == MAX_FRAMES, "max frames");
    let over = vec![0i32; (MAX_FRAMES + 1) * BOOKS];
    ensure!(check_codes(&over).is_err(), "frames above cap");
    ensure!(
        check_codes_for(&over, 750)? == MAX_FRAMES + 1,
        "derived codec capacity"
    );
    let above_generation = vec![0i32; 751 * BOOKS];
    ensure!(
        check_codes_for(&above_generation, 750).is_err(),
        "above generation cap"
    );
    Ok(())
}

#[test]
fn sliding_window_keeps_the_causal_band() {
    let window = 72;
    assert!(slide_keeps(71, 0, window));
    assert!(!slide_keeps(72, 0, window));
    assert!(!slide_keeps(79, 0, window));
    assert!(slide_keeps(79, 8, window));
    assert!(!slide_keeps(79, 7, window));
    assert!(slide_keeps(3, 0, window));
    assert!(!slide_keeps(5, 6, window));
}

#[test]
fn nominal_defect_and_causal_miss_use_separate_statuses() -> Result<()> {
    let got = [1.0f32];
    let zero = [0.0f32];
    let mut defect = false;
    let mut protocol = false;
    record(
        score_nominal("probe", &got, &zero, 0.0, 0.0)?,
        &mut defect,
        &mut protocol,
    );
    match finish_gate(defect, protocol) {
        Ok(()) => bail!("nominal defect"),
        Err(err) => ensure!(err.to_string() == "candidate DEFECT", "candidate DEFECT"),
    }
    defect = false;
    protocol = false;
    record(
        score_control("probe", &got, &zero, 1.0, 1.0)?,
        &mut defect,
        &mut protocol,
    );
    match finish_gate(defect, protocol) {
        Ok(()) => bail!("control miss"),
        Err(err) => ensure!(err.to_string() == "protocol FAIL", "protocol FAIL"),
    }
    let inside = [0.0f32; FRAME_SAMPLES];
    let mut outside = inside;
    outside[0] = f32::from_bits(1);
    defect = false;
    protocol = false;
    record(
        score_causal("probe", &outside, &inside)?,
        &mut defect,
        &mut protocol,
    );
    ensure!(!defect && protocol, "causal miss status");
    match finish_gate(defect, protocol) {
        Ok(()) => bail!("causal miss"),
        Err(err) => ensure!(err.to_string() == "protocol FAIL", "protocol FAIL"),
    }
    defect = false;
    protocol = false;
    record(
        score_causal("probe", &inside, &inside)?,
        &mut defect,
        &mut protocol,
    );
    finish_gate(defect, protocol)?;
    Ok(())
}

fn write_u32(out: &mut impl Write, value: u32) -> Result<()> {
    out.write_all(&value.to_le_bytes())?;
    Ok(())
}

fn write_u64(out: &mut impl Write, value: u64) -> Result<()> {
    out.write_all(&value.to_le_bytes())?;
    Ok(())
}

fn write_tokenizer_record(
    out: &mut impl Write,
    name: &str,
    dtype: Dtype,
    shape: &[usize],
    data: &[u8],
) -> Result<()> {
    let dtype_name = format!("{dtype:?}");
    write_u32(
        out,
        u32::try_from(name.len()).context("tensor name length")?,
    )?;
    out.write_all(name.as_bytes())?;
    write_u32(
        out,
        u32::try_from(dtype_name.len()).context("dtype name length")?,
    )?;
    out.write_all(dtype_name.as_bytes())?;
    write_u32(out, u32::try_from(shape.len()).context("shape rank")?)?;
    for dim in shape {
        write_u64(out, u64::try_from(*dim).context("shape dim")?)?;
    }
    write_u64(
        out,
        u64::try_from(data.len()).context("tensor byte length")?,
    )?;
    out.write_all(data)?;
    Ok(())
}

#[test]
#[ignore = "Breeze tokenizer load parity: FF_BREEZE_TOKENIZER FF_BREEZE_INVENTORY"]
fn breeze_tokenizer_load_matches_published_bytes() -> Result<()> {
    let path = PathBuf::from(
        std::env::var_os("FF_BREEZE_TOKENIZER").context("FF_BREEZE_TOKENIZER missing")?,
    );
    let inventory = PathBuf::from(
        std::env::var_os("FF_BREEZE_INVENTORY").context("FF_BREEZE_INVENTORY missing")?,
    );
    let bytes = std::fs::read(&path).context("tokenizer weights")?;
    let header = crate::checkpoint::SafetensorsHeader::parse_map(
        &bytes,
        crate::checkpoint::HeaderPolicy::Checkpoint,
    )
    .context("tokenizer safetensors")?;
    let published = SafeTensors::deserialize(&bytes).context("tokenizer safetensors")?;
    let mut header_names: Vec<String> = header
        .entries()
        .map(|(name, _, _, _)| name.to_string())
        .collect();
    header_names.sort();
    let mut published_names: Vec<String> =
        published.names().into_iter().map(str::to_string).collect();
    published_names.sort();
    ensure!(header_names == published_names, "tensor name set");
    let mut out = BufWriter::new(std::fs::File::create(&inventory)?);
    out.write_all(b"BRZTOK1\n")?;
    write_u64(
        &mut out,
        u64::try_from(header_names.len()).context("tensor count")?,
    )?;
    let mut total = 0u64;
    for name in &header_names {
        let view = header.tensor(&bytes, name)?;
        let published_view = published
            .tensor(name)
            .with_context(|| format!("missing {name}"))?;
        ensure!(view.dtype() == published_view.dtype(), "{name} dtype");
        ensure!(view.shape() == published_view.shape(), "{name} shape");
        ensure!(view.data() == published_view.data(), "{name} bytes");
        write_tokenizer_record(&mut out, name, view.dtype(), view.shape(), view.data())?;
        total += u64::try_from(view.data().len()).context("tensor byte length")?;
    }
    out.flush()?;
    println!("BREEZE_TOK_OK tensors={} bytes={total}", header_names.len());
    Ok(())
}

#[test]
#[ignore = "requires GPU lease, frozen floors, and external fixtures"]
fn n8_m2_candidate() -> Result<()> {
    let floors_path = env_file("N8_M2_FLOORS")?;
    let weights = env_file("N8_M2_WEIGHTS")?;
    let wavs = env_file("N8_M2_REF_WAV")?;
    let short_path = env_file("N8_M2_SHORT_CODES")?;
    let real_path = env_file("N8_M2_REAL_CODES")?;
    let clone_a = env_file("N8_M2_CLONE_A")?;
    let clone_b = env_file("N8_M2_CLONE_B")?;
    let clone_report = env_file("N8_M2_CLONE_REPORT")?;
    let floors: Value = serde_json::from_slice(&std::fs::read(&floors_path).context("floors")?)
        .context("floors")?;
    ensure!(floors["schema"].as_str() == Some("n8-m2-wav-v1"), "schema");
    ensure!(
        floors["candidate_run"].as_bool() == Some(false),
        "candidate_run"
    );
    let (short_max, short_rmse) = lock_cell(
        &floors,
        "short",
        7680,
        4,
        SHORT_MAX.to_bits(),
        SHORT_RMSE.to_bits(),
    )?;
    let (syn_max, syn_rmse) = lock_cell(
        &floors,
        "syn",
        153600,
        80,
        SYN_MAX.to_bits(),
        SYN_RMSE.to_bits(),
    )?;
    let (real_max, real_rmse) = lock_cell(
        &floors,
        "real",
        153600,
        80,
        REAL_MAX.to_bits(),
        REAL_RMSE.to_bits(),
    )?;
    let sampled_path = env_file("N8_M2_SAMPLED_FLOORS")?;
    let sampled_wav = env_file("N8_M2_SAMPLED_WAV")?;
    let sampled_en = env_file("N8_M2_SAMPLED_EN")?;
    let sampled_zh = env_file("N8_M2_SAMPLED_ZH")?;
    let sampled: Value =
        serde_json::from_slice(&std::fs::read(&sampled_path).context("sampled floors")?)
            .context("sampled floors")?;
    ensure!(
        sampled["schema"].as_str() == Some("n8-m2-wav-sampled-v1"),
        "sampled schema"
    );
    ensure!(
        sampled["candidate_run"].as_bool() == Some(false),
        "sampled candidate_run"
    );
    let (en_max, en_rmse) = lock_cell(
        &sampled,
        "voice-design-en",
        71_040,
        37,
        EN_MAX.to_bits(),
        EN_RMSE.to_bits(),
    )?;
    let (zh_max, zh_rmse) = lock_cell(
        &sampled,
        "voice-design-zh",
        96_000,
        50,
        ZH_MAX.to_bits(),
        ZH_RMSE.to_bits(),
    )?;
    let report: Value =
        serde_json::from_slice(&std::fs::read(&clone_report).context("clone report")?)
            .context("clone report")?;
    ensure!(
        report["schema"].as_str() == Some("n8-m2-clone-v1"),
        "Runner FAIL clone schema"
    );
    ensure!(
        report["candidate_run"].as_bool() == Some(false),
        "Runner FAIL clone candidate_run"
    );
    ensure!(
        report["encoder_calls"].as_u64() == Some(2),
        "Runner FAIL encoder_calls"
    );
    ensure!(
        report["codes_differ"].as_bool() == Some(true),
        "Runner FAIL codes_differ"
    );
    let clone_frames = usize::try_from(
        report["frames"]
            .as_u64()
            .context("Runner FAIL clone frames")?,
    )?;
    ensure!(
        (1..=MAX_FRAMES).contains(&clone_frames),
        "Runner FAIL clone frames"
    );
    ensure!(
        report["samples"].as_u64() == Some((clone_frames * FRAME_SAMPLES) as u64),
        "Runner FAIL clone samples"
    );
    let short_codes = host_codes(&short_path, 4)?;
    let real_codes = host_codes(&real_path, 80)?;
    let syn_codes = synthetic(80);
    check_codes(&syn_codes)?;
    let clone_left = host_codes(&clone_a, clone_frames)?;
    let clone_right = host_codes(&clone_b, clone_frames)?;
    ensure!(clone_left != clone_right, "Runner FAIL clone codes");
    let short_ref = host_f32(&wavs, "short_nominal", 7680)?;
    let syn_ref = host_f32(&wavs, "syn_nominal", 153600)?;
    let real_ref = host_f32(&wavs, "real_nominal", 153600)?;
    let en_codes = host_codes(&sampled_en, 37)?;
    let zh_codes = host_codes(&sampled_zh, 50)?;
    let en_ref = host_f32(&sampled_wav, "voice-design-en", 71_040)?;
    let zh_ref = host_f32(&sampled_wav, "voice-design-zh", 96_000)?;
    let device = super::super::Device::new(0)?;
    let mut tok = super::Tokenizer::load(&weights, &device)?;
    tok.set_graph(false);
    let clone_samples = clone_frames * FRAME_SAMPLES;
    let eager_short_n = decoded(&mut tok, &short_codes, 7680)?;
    let eager_short_c = decoded(&mut tok, &plant(&short_codes, 0)?, 7680)?;
    let eager_short_k = decoded(&mut tok, &plant(&short_codes, 3)?, 7680)?;
    let eager_syn_n = decoded(&mut tok, &syn_codes, 153600)?;
    let eager_syn_c = decoded(&mut tok, &plant(&syn_codes, 0)?, 153600)?;
    let eager_syn_k = decoded(&mut tok, &plant(&syn_codes, 79)?, 153600)?;
    let eager_real_n = decoded(&mut tok, &real_codes, 153600)?;
    let eager_real_c = decoded(&mut tok, &plant(&real_codes, 0)?, 153600)?;
    let eager_real_k = decoded(&mut tok, &plant(&real_codes, 79)?, 153600)?;
    let eager_left = decoded(&mut tok, &clone_left, clone_samples)?;
    let eager_right = decoded(&mut tok, &clone_right, clone_samples)?;
    let eager_en_n = decoded(&mut tok, &en_codes, 71_040)?;
    let eager_en_c = decoded(&mut tok, &plant(&en_codes, 0)?, 71_040)?;
    let eager_en_k = decoded(&mut tok, &plant(&en_codes, 36)?, 71_040)?;
    let eager_zh_n = decoded(&mut tok, &zh_codes, 96_000)?;
    let eager_zh_c = decoded(&mut tok, &plant(&zh_codes, 0)?, 96_000)?;
    let eager_zh_k = decoded(&mut tok, &plant(&zh_codes, 49)?, 96_000)?;
    tok.set_graph(true);
    let short_n = decoded(&mut tok, &short_codes, 7680)?;
    let short_c = decoded(&mut tok, &plant(&short_codes, 0)?, 7680)?;
    let short_k = decoded(&mut tok, &plant(&short_codes, 3)?, 7680)?;
    let syn_n = decoded(&mut tok, &syn_codes, 153600)?;
    let syn_c = decoded(&mut tok, &plant(&syn_codes, 0)?, 153600)?;
    let syn_k = decoded(&mut tok, &plant(&syn_codes, 79)?, 153600)?;
    let real_n = decoded(&mut tok, &real_codes, 153600)?;
    let real_c = decoded(&mut tok, &plant(&real_codes, 0)?, 153600)?;
    let real_k = decoded(&mut tok, &plant(&real_codes, 79)?, 153600)?;
    let left = decoded(&mut tok, &clone_left, clone_samples)?;
    let right = decoded(&mut tok, &clone_right, clone_samples)?;
    let en_n = decoded(&mut tok, &en_codes, 71_040)?;
    let en_c = decoded(&mut tok, &plant(&en_codes, 0)?, 71_040)?;
    let en_k = decoded(&mut tok, &plant(&en_codes, 36)?, 71_040)?;
    let zh_n = decoded(&mut tok, &zh_codes, 96_000)?;
    let zh_c = decoded(&mut tok, &plant(&zh_codes, 0)?, 96_000)?;
    let zh_k = decoded(&mut tok, &plant(&zh_codes, 49)?, 96_000)?;
    let short_replay = decoded(&mut tok, &short_codes, 7680)?;
    let launches = real_n.launches;
    for count in [
        eager_short_n.launches,
        eager_real_n.launches,
        short_n.launches,
        short_c.launches,
        short_k.launches,
        syn_n.launches,
        syn_c.launches,
        syn_k.launches,
        real_n.launches,
        real_c.launches,
        real_k.launches,
        left.launches,
        right.launches,
        en_n.launches,
        en_c.launches,
        en_k.launches,
        zh_n.launches,
        zh_c.launches,
        zh_k.launches,
        short_replay.launches,
    ] {
        ensure!(count == launches, "Runner FAIL launch count");
    }
    let lengths = [4usize, 80, clone_frames, 37, 50];
    let mut distinct = 0u64;
    for (index, len) in lengths.iter().enumerate() {
        if !lengths[..index].contains(len) {
            distinct += 1;
        }
    }
    let graph_calls = 18u64;
    let captures = tok.graph_captures();
    let graph_launches = tok.graph_launches();
    println!("weight_bytes={}", tok.weight_bytes());
    println!("launches={launches}");
    println!("graphs captures={captures} launches={graph_launches}");
    ensure!(
        captures == distinct && graph_launches == graph_calls - distinct,
        "tokenizer graphs"
    );
    for (name, graph, eager) in [
        ("short", &short_n.samples, &eager_short_n.samples),
        ("short_control", &short_c.samples, &eager_short_c.samples),
        ("short_causal", &short_k.samples, &eager_short_k.samples),
        ("syn", &syn_n.samples, &eager_syn_n.samples),
        ("syn_control", &syn_c.samples, &eager_syn_c.samples),
        ("syn_causal", &syn_k.samples, &eager_syn_k.samples),
        ("real", &real_n.samples, &eager_real_n.samples),
        ("real_control", &real_c.samples, &eager_real_c.samples),
        ("real_causal", &real_k.samples, &eager_real_k.samples),
        ("clone_a", &left.samples, &eager_left.samples),
        ("clone_b", &right.samples, &eager_right.samples),
        ("en", &en_n.samples, &eager_en_n.samples),
        ("en_control", &en_c.samples, &eager_en_c.samples),
        ("en_causal", &en_k.samples, &eager_en_k.samples),
        ("zh", &zh_n.samples, &eager_zh_n.samples),
        ("zh_control", &zh_c.samples, &eager_zh_c.samples),
        ("zh_causal", &zh_k.samples, &eager_zh_k.samples),
        ("short_replay", &short_replay.samples, &short_n.samples),
    ] {
        ensure!(same_bytes(graph, eager), "graph waveform {name}");
        println!("GRAPH waveform={name} max_abs=0");
    }
    println!("host_download_bytes={}", real_n.samples.len() * 4);
    println!("mask=sliding_window_causal window=72");
    let mut defect = false;
    let mut protocol = false;
    record(
        score_nominal("short", &short_n.samples, &short_ref, short_max, short_rmse)?,
        &mut defect,
        &mut protocol,
    );
    record(
        score_control("short", &short_c.samples, &short_ref, short_max, short_rmse)?,
        &mut defect,
        &mut protocol,
    );
    measure_prefix("short", &short_k.samples, &short_ref, short_max, short_rmse)?;
    record(
        score_causal("short", &short_k.samples, &short_n.samples)?,
        &mut defect,
        &mut protocol,
    );
    record(
        score_nominal("syn", &syn_n.samples, &syn_ref, syn_max, syn_rmse)?,
        &mut defect,
        &mut protocol,
    );
    record(
        score_control("syn", &syn_c.samples, &syn_ref, syn_max, syn_rmse)?,
        &mut defect,
        &mut protocol,
    );
    measure_prefix("syn", &syn_k.samples, &syn_ref, syn_max, syn_rmse)?;
    record(
        score_causal("syn", &syn_k.samples, &syn_n.samples)?,
        &mut defect,
        &mut protocol,
    );
    record(
        score_nominal("real", &real_n.samples, &real_ref, real_max, real_rmse)?,
        &mut defect,
        &mut protocol,
    );
    record(
        score_control("real", &real_c.samples, &real_ref, real_max, real_rmse)?,
        &mut defect,
        &mut protocol,
    );
    measure_prefix("real", &real_k.samples, &real_ref, real_max, real_rmse)?;
    record(
        score_causal("real", &real_k.samples, &real_n.samples)?,
        &mut defect,
        &mut protocol,
    );
    record(
        score_nominal("voice-design-en", &en_n.samples, &en_ref, en_max, en_rmse)?,
        &mut defect,
        &mut protocol,
    );
    record(
        score_control("voice-design-en", &en_c.samples, &en_ref, en_max, en_rmse)?,
        &mut defect,
        &mut protocol,
    );
    measure_prefix("voice-design-en", &en_k.samples, &en_ref, en_max, en_rmse)?;
    record(
        score_causal("voice-design-en", &en_k.samples, &en_n.samples)?,
        &mut defect,
        &mut protocol,
    );
    measure_frame0("voice-design-en", &en_n.samples, &en_ref)?;
    record(
        score_nominal("voice-design-zh", &zh_n.samples, &zh_ref, zh_max, zh_rmse)?,
        &mut defect,
        &mut protocol,
    );
    record(
        score_control("voice-design-zh", &zh_c.samples, &zh_ref, zh_max, zh_rmse)?,
        &mut defect,
        &mut protocol,
    );
    measure_prefix("voice-design-zh", &zh_k.samples, &zh_ref, zh_max, zh_rmse)?;
    record(
        score_causal("voice-design-zh", &zh_k.samples, &zh_n.samples)?,
        &mut defect,
        &mut protocol,
    );
    let texts_equal = same_bytes(&short_n.samples, &real_n.samples);
    if texts_equal {
        protocol = true;
    }
    println!("TWO_TEXT equal={texts_equal}");
    let clone_equal = same_bytes(&left.samples, &right.samples);
    if clone_equal || left.samples.len() != right.samples.len() {
        protocol = true;
    }
    println!("CLONE frames={clone_frames} bytes_equal={clone_equal} encoder_calls=2");
    listen("short.wav", &short_n.samples)?;
    listen("real.wav", &real_n.samples)?;
    listen("clone-a.wav", &left.samples)?;
    listen("clone-b.wav", &right.samples)?;
    finish_gate(defect, protocol)
}

#[test]
#[ignore = "requires GPU lease, frozen floors, and external fixtures"]
fn tf32_taps_match_the_tf32_publisher_arm() -> Result<()> {
    let floors_path = env_file("N8_M2_FLOORS")?;
    let weights = env_file("N8_M2_WEIGHTS")?;
    let publisher = env_file("N8_M2_PUBLISHER_WAV")?;
    let short_path = env_file("N8_M2_SHORT_CODES")?;
    let real_path = env_file("N8_M2_REAL_CODES")?;
    let floors: Value = serde_json::from_slice(&std::fs::read(&floors_path).context("floors")?)
        .context("floors")?;
    ensure!(floors["schema"].as_str() == Some("n8-m2-wav-v1"), "schema");
    let cells = [
        (
            "short",
            host_codes(&short_path, 4)?,
            7680,
            lock_cell(
                &floors,
                "short",
                7680,
                4,
                SHORT_MAX.to_bits(),
                SHORT_RMSE.to_bits(),
            )?,
        ),
        (
            "syn",
            synthetic(80),
            153_600,
            lock_cell(
                &floors,
                "syn",
                153_600,
                80,
                SYN_MAX.to_bits(),
                SYN_RMSE.to_bits(),
            )?,
        ),
        (
            "real",
            host_codes(&real_path, 80)?,
            153_600,
            lock_cell(
                &floors,
                "real",
                153_600,
                80,
                REAL_MAX.to_bits(),
                REAL_RMSE.to_bits(),
            )?,
        ),
    ];
    let device = super::super::Device::new(0)?;
    ensure!(
        matches!(
            device.info.arch,
            crate::backend::setup::DeviceArchitecture::Cuda(sm) if sm >= 80
        ),
        "Runner FAIL TF32 needs sm80 or newer"
    );
    let mut tf32 = super::Tokenizer::load(&weights, &device)?;
    ensure!(
        tf32.pre_conv.taps
            && tf32.ups[0].taps
            && tf32.blocks[3].units[2].conv7.taps
            && !tf32.nexts[0].dw.taps
            && !tf32.tail_conv.taps,
        "Runner FAIL TF32 layer selection"
    );
    let mut plain = super::Tokenizer::load_with(&weights, &device, MAX_FRAMES, false)?;
    ensure!(
        !plain.pre_conv.taps && !plain.ups[0].taps,
        "Runner FAIL F32 layer selection"
    );
    plain.set_graph(false);
    let mut defect = false;
    let mut protocol = false;
    for (name, codes, samples, (tau_max, tau_rmse)) in &cells {
        let expected = host_f32(&publisher, &format!("{name}_nominal"), *samples)?;
        tf32.set_graph(false);
        let eager = decoded(&mut tf32, codes, *samples)?;
        let planted = decoded(&mut tf32, &plant(codes, codes.len() / BOOKS - 1)?, *samples)?;
        tf32.set_graph(true);
        let graph = decoded(&mut tf32, codes, *samples)?;
        let full = decoded(&mut plain, codes, *samples)?;
        record(
            score_nominal(
                &format!("{name}_tf32"),
                &eager.samples,
                &expected,
                *tau_max,
                *tau_rmse,
            )?,
            &mut defect,
            &mut protocol,
        );
        let (max_abs, rmse) = difference(&full.samples, &expected)?;
        println!(
            "MEASURE tensor={name}_f32 plant=nominal bar_source=unscored max_abs={max_abs:?} rmse={rmse:?} status=UNSCORED"
        );
        record(
            score_causal(&format!("{name}_tf32"), &planted.samples, &eager.samples)?,
            &mut defect,
            &mut protocol,
        );
        let differs = !same_bytes(&eager.samples, &full.samples);
        println!(
            "METRIC tensor={name}_tf32_path plant=f32_layout bar_source=bit_identity detect=bits differs={differs} status={}",
            if differs { "PASS" } else { "PROTOCOL_FAIL" }
        );
        protocol |= !differs;
        ensure!(
            same_bytes(&graph.samples, &eager.samples),
            "graph waveform {name}"
        );
        ensure!(
            graph.launches == eager.launches,
            "Runner FAIL launch count {name}"
        );
    }
    finish_gate(defect, protocol)
}

fn listen(name: &str, samples: &[f32]) -> Result<()> {
    let Ok(dir) = std::env::var("N8_M2_LISTEN_DIR") else {
        return Ok(());
    };
    let dir = PathBuf::from(dir);
    std::fs::create_dir_all(&dir).context("N8_M2_LISTEN_DIR")?;
    let data_bytes = u32::try_from(samples.len().checked_mul(2).context("listen length")?)
        .context("listen length")?;
    let mut data = Vec::with_capacity(44 + data_bytes as usize);
    let rate = 24_000u32;
    data.extend_from_slice(b"RIFF");
    data.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    data.extend_from_slice(b"WAVEfmt ");
    data.extend_from_slice(&16u32.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&rate.to_le_bytes());
    data.extend_from_slice(&(rate * 2).to_le_bytes());
    data.extend_from_slice(&2u16.to_le_bytes());
    data.extend_from_slice(&16u16.to_le_bytes());
    data.extend_from_slice(b"data");
    data.extend_from_slice(&data_bytes.to_le_bytes());
    for sample in samples {
        let pcm = (f64::from(sample.clamp(-1.0, 1.0)) * 32767.0).round() as i32;
        data.extend_from_slice(&(pcm.clamp(-32767, 32767) as i16).to_le_bytes());
    }
    std::fs::write(dir.join(name), data).with_context(|| format!("listen {name}"))?;
    println!("LISTEN file={name} samples={}", samples.len());
    Ok(())
}
