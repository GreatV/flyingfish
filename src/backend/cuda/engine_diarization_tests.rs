use super::*;
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::path::{Path, PathBuf};

fn read_f32(fixture: &SafeTensors<'_>, key: &str) -> Result<Vec<f32>> {
    let tensor = fixture.tensor(key)?;
    ensure!(tensor.dtype() == Dtype::F32, "fixture {key} is not F32");
    Ok(tensor
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|value| f32::from_le_bytes(*value))
        .collect())
}

fn read_i64(fixture: &SafeTensors<'_>, key: &str) -> Result<Vec<i64>> {
    let tensor = fixture.tensor(key)?;
    ensure!(tensor.dtype() == Dtype::I64, "fixture {key} is not I64");
    Ok(tensor
        .data()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|value| i64::from_le_bytes(*value))
        .collect())
}

fn read_bool(fixture: &SafeTensors<'_>, key: &str) -> Result<Vec<bool>> {
    let tensor = fixture.tensor(key)?;
    ensure!(tensor.dtype() == Dtype::BOOL, "fixture {key} is not BOOL");
    Ok(tensor.data().iter().map(|value| *value != 0).collect())
}

fn batch_f32(values: &[f32], batch: usize, batch_size: usize) -> Result<&[f32]> {
    ensure!(
        batch_size > 0 && values.len().is_multiple_of(batch_size) && batch < batch_size,
        "fixture batch extent"
    );
    let width = values.len() / batch_size;
    Ok(&values[batch * width..(batch + 1) * width])
}

fn batch_bool(values: &[bool], batch: usize, batch_size: usize) -> Result<&[bool]> {
    ensure!(
        batch_size > 0 && values.len().is_multiple_of(batch_size) && batch < batch_size,
        "fixture batch extent"
    );
    let width = values.len() / batch_size;
    Ok(&values[batch * width..(batch + 1) * width])
}

fn measure(cell: &str, left: &[f32], right: &[f32], floors: &Value) -> Result<bool> {
    let tau = &floors["metrics"][cell]["tau"];
    let max_tau = tau["max_abs"]
        .as_f64()
        .context("missing frozen max_abs tau")?;
    let rmse_tau = tau["rmse"].as_f64().context("missing frozen rmse tau")?;
    let (maximum, rmse) = crate::verify::max_abs_rmse(cell, left, right)?;
    let pass = maximum <= max_tau && rmse <= rmse_tau;
    println!(
        "DIARIZATION_M2_CELL cell={cell} max_abs={maximum:e} tau={max_tau:e} rmse={rmse:e} tau_rmse={rmse_tau:e} {}",
        if pass { "PASS" } else { "DEFECT" }
    );
    Ok(pass)
}

fn exact_i64(cell: &str, left: &[i64], right: &[i64]) -> bool {
    let pass = left == right;
    println!(
        "DIARIZATION_M2_EXACT cell={cell} {}",
        if pass { "PASS" } else { "DEFECT" }
    );
    pass
}

fn exact_bool(cell: &str, left: &[bool], right: &[bool]) -> bool {
    let pass = left == right;
    println!(
        "DIARIZATION_M2_MASK cell={cell} {}",
        if pass { "PASS" } else { "DEFECT" }
    );
    pass
}

fn read_wave(path: &Path) -> Result<Vec<f32>> {
    crate::media::read_wav(std::fs::File::open(path)?, 16000)
}

fn before_snapshot(
    fixture: &SafeTensors<'_>,
    batch: usize,
    batch_size: usize,
    cache_frames: usize,
    hidden: usize,
    config: ChunkConfig,
) -> Result<SpeakerSnapshot> {
    let cache_elements = cache_frames * hidden;
    let fifo_elements = config.fifo as usize * hidden;
    let cache = read_f32(fixture, "before.embeds")?;
    let fifo = read_f32(fixture, "before.fifo")?;
    let probs = read_f32(fixture, "before.probs")?;
    let mut state_fifo = vec![0.0; cache_elements];
    state_fifo[..fifo_elements].copy_from_slice(batch_f32(&fifo, batch, batch_size)?);
    Ok(SpeakerSnapshot {
        cache: batch_f32(&cache, batch, batch_size)?.to_vec(),
        fifo: state_fifo,
        probs: batch_f32(&probs, batch, batch_size)?.to_vec(),
        cache_len: read_i64(fixture, "before.num_cache_frames")?[0] as usize,
        fifo_len: read_i64(fixture, "before.num_fifo_frames")?[0] as usize,
        fifo_capacity: config.fifo as usize,
        update_period: config.update as usize,
        compressed: read_i64(fixture, "before.is_compressed")?[0] != 0,
        initialized: read_i64(fixture, "before.is_initialized")?[0] != 0,
    })
}

fn tie_relaxed(floors: &Value, label: &str, number: usize) -> Result<bool> {
    let entries = floors["arm_reports"]["media-CPU-r2"]["cache_compressions"]
        .as_array()
        .context("missing canonical compression records")?;
    for entry in entries {
        if entry["label"].as_str() == Some(label) && entry["number"].as_u64() == Some(number as u64)
        {
            return Ok(entry["zero_finite_cutoff_gaps"]
                .as_u64()
                .context("missing zero-gap count")?
                > 0);
        }
    }
    Ok(false)
}

struct CompressionContext<'a> {
    path: &'a Path,
    cell_prefix: &'a str,
    batch: usize,
    batch_size: usize,
    floors: &'a Value,
    relaxed: bool,
}

fn compression_compare(update: &CacheUpdate, context: &CompressionContext<'_>) -> Result<usize> {
    let bytes = std::fs::read(context.path)?;
    let fixture = SafeTensors::deserialize(&bytes)?;
    let mut defects = 0;
    for (name, candidate) in [
        ("source_embeds", &update.source_embeds),
        ("source_probs", &update.source_probs),
        ("selected_embeds", &update.selected_embeds),
        ("selected_probs", &update.selected_probs),
    ] {
        let values = read_f32(&fixture, name)?;
        let expected = batch_f32(&values, context.batch, context.batch_size)?;
        if !measure(
            &format!("{}/{name}", context.cell_prefix),
            expected,
            candidate,
            context.floors,
        )? {
            defects += 1;
        }
    }
    let selected = read_i64(&fixture, "selected_indices")?;
    ensure!(
        context.batch_size > 0
            && selected.len().is_multiple_of(context.batch_size)
            && context.batch < context.batch_size,
        "selected index batch extent"
    );
    let width = selected.len() / context.batch_size;
    let expected = selected[context.batch * width..(context.batch + 1) * width].to_vec();
    let actual: Vec<i64> = update
        .selected_indices
        .iter()
        .map(|&value| i64::from(value))
        .collect();
    if context.relaxed {
        println!(
            "DIARIZATION_M2_TIE cell={} payload_only=true",
            context.cell_prefix
        );
    } else if !exact_i64(
        &format!("{}/selected_indices", context.cell_prefix),
        &expected,
        &actual,
    ) {
        defects += 1;
    }
    Ok(defects)
}

#[test]
fn mel_blocks_borrow_aligned_frames_and_pad_only_the_tail() -> Result<()> {
    let bins = 128;
    let factor = 8;
    for frames in [0usize, 1, 7, 8, 9, 48, 64, 104] {
        let input: Vec<_> = (0..frames * bins)
            .map(|i| {
                if i % 131 == 0 {
                    -0.0
                } else {
                    (i % 251) as f32 - 125.5
                }
            })
            .collect();
        let stacked = stack_features(&input, bins, factor)?;
        let mut reference = vec![0.0f32; frames.div_ceil(factor) * factor * bins];
        for (dst, src) in reference
            .chunks_mut(factor * bins)
            .zip(input.chunks(factor * bins))
        {
            dst[..src.len()].copy_from_slice(src);
        }
        assert!(
            stacked
                .iter()
                .map(|x| x.to_bits())
                .eq(reference.iter().map(|x| x.to_bits()))
        );
        if frames.is_multiple_of(factor) {
            assert!(matches!(stacked, Cow::Borrowed(_)));
            assert!(std::ptr::eq(stacked.as_ref(), input.as_slice()));
        } else {
            assert!(matches!(stacked, Cow::Owned(_)));
            assert_ne!(stacked.as_ptr(), input.as_ptr());
        }
        if frames >= factor {
            reference.rotate_left(bins);
            assert_ne!(&*stacked, reference.as_slice());
        }
    }
    assert!(stack_features(&[1.0], bins, factor).is_err());
    assert!(stack_features(&[], 0, factor).is_err());
    assert!(stack_features(&[], bins, 0).is_err());
    assert!(stack_features(&[], bins, usize::MAX).is_err());
    assert!(stack_features(&[1.0], 1, usize::MAX).is_err());
    Ok(())
}

#[test]
fn diarization_fifo_source_span_is_cache_fifo_chunk() {
    let span = fifo_source_span(0, 255, 9);
    assert_eq!(span, 264);
    assert!(span <= 268);
}

#[test]
fn diarization_full_input_embedding_capacity_covers_full_clip() {
    let rows = input_embedding_rows(684, 5000);
    assert_eq!(rows, 5000);
    assert!(rows as usize >= 12001usize.div_ceil(8));
}

#[test]
fn diarization_rejects_non_prefix_masks() -> Result<()> {
    let holed: Vec<bool> = (0..64).map(|frame| frame != 20).collect();
    let error = require_prefix_mask(&holed).expect_err("interior-hole mask accepted");
    ensure!(
        error.to_string().contains("first hole at frame 20"),
        "diarization mask error does not name the first hole: {error}"
    );
    let padded: Vec<bool> = (0..64).map(|frame| frame < 50).collect();
    require_prefix_mask(&padded)?;
    require_prefix_mask(&[true; 64])?;
    Ok(())
}

#[test]
#[ignore = "requires GPU lease and external fixtures"]
fn diarization_encoder_and_head_match_frozen_reference() -> Result<()> {
    let model = PathBuf::from(
        std::env::var_os("FF_DIARIZATION_MODEL").context("diarization model missing")?,
    );
    let fixtures = PathBuf::from(
        std::env::var_os("FF_DIARIZATION_FIXTURES").context("diarization fixtures missing")?,
    );
    let floors = PathBuf::from(
        std::env::var_os("FF_DIARIZATION_FLOORS").context("diarization floors missing")?,
    );
    let floors: Value = serde_json::from_slice(&std::fs::read(floors)?)?;
    ensure!(
        floors["status"] == "FROZEN",
        "diarization references are not frozen"
    );
    let device = Device::new(0)?;
    let mut engine = Diarization::load(&model, &device)?;
    let difference = |cell: &str, candidate: &[f32], reference: &[f32]| -> Result<(f64, f64)> {
        crate::verify::max_abs_rmse(cell, candidate, reference)
    };
    let mut defects = 0;
    let mut first = None;
    for (case, valid) in [
        ("tail7", 7),
        ("production684", 5471),
        ("tail8", 8),
        ("production541", 4327),
        ("tail9", 9),
        ("tail65", 63),
    ] {
        let bytes = std::fs::read(fixtures.join(format!("components/{case}-b1.safetensors")))?;
        let fixture = SafeTensors::deserialize(&bytes)?;
        let read = |key: &str| -> Result<Vec<f32>> {
            let tensor = fixture.tensor(key)?;
            ensure!(tensor.dtype() == Dtype::F32, "frame fixture must be F32");
            Ok(tensor
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
                .collect())
        };
        let features = read("features")?;
        let expected = read("logits")?;
        let actual = engine.frame_logits(&features, valid)?;
        let limit = &floors["metrics"][format!("components/{case}.safetensors/logits")]["tau"];
        let max_limit = limit["max_abs"]
            .as_f64()
            .context("missing frame max_abs floor")?;
        let rms_limit = limit["rmse"].as_f64().context("missing frame RMSE floor")?;
        let (maximum, rmse) = difference(&format!("diarization.frame.{case}"), &actual, &expected)?;
        let pass = maximum <= max_limit && rmse <= rms_limit;
        defects += usize::from(!pass);
        println!(
            "DIARIZATION_FRAME case={case} max_abs={maximum:e} tau={max_limit:e} rmse={rmse:e} tau_rmse={rms_limit:e} {}",
            if pass { "PASS" } else { "DEFECT" }
        );
        let mut mutant = actual.clone();
        let speakers = engine.spec.speakers as usize;
        for row in 0..actual.len() / speakers {
            let source = (row / 8 * 8) + ((row % 8) ^ 1);
            mutant[row * speakers..(row + 1) * speakers]
                .copy_from_slice(&actual[source * speakers..(source + 1) * speakers]);
        }
        let (control_abs, control_rmse) = difference(
            &format!("diarization.frame.{case}.control"),
            &mutant,
            &expected,
        )?;
        let detected = control_abs > 10. * max_limit && control_rmse > 10. * rms_limit;
        defects += usize::from(!detected);
        println!(
            "DIARIZATION_PHASE_CONTROL case={case} max_abs={control_abs:e} rmse={control_rmse:e} detected={detected}"
        );
        if case == "tail7" {
            first = Some((features, actual));
        }
    }
    let (features, expected) = first.context("missing repeat case")?;
    let repeat = engine.frame_logits(&features, 7)?;
    let reset = expected
        .iter()
        .zip(&repeat)
        .all(|(a, b)| a.to_bits() == b.to_bits());
    defects += usize::from(!reset);
    let oversized = vec![
        0f32;
        ((engine.max_rows + 1) * engine.spec.factor * engine.spec.mel.mel_bins)
            as usize
    ];
    ensure!(
        engine
            .frame_logits(&oversized, oversized.len() / 128)
            .is_err(),
        "capacity bound accepted oversized window"
    );
    let verdict = if defects == 0 { "PASS" } else { "DEFECT" };
    println!(
        "DIARIZATION_FRAME_GATE {verdict} cells=6 layers=31 phases=8 eager=true scratch_replay_exact={reset} attention_workspace_bytes={} defects={defects}",
        engine.attention_workspace_bytes()
    );
    ensure!(
        defects == 0,
        "diarization frame classification has {defects} DEFECTs"
    );
    Ok(())
}

#[test]
#[ignore = "requires GPU lease and external fixtures"]
fn diarization_speaker_cache_matches_frozen_reference() -> Result<()> {
    let model = PathBuf::from(
        std::env::var_os("FF_DIARIZATION_MODEL").context("diarization model missing")?,
    );
    let root = PathBuf::from(
        std::env::var_os("FF_DIARIZATION_FIXTURES").context("diarization fixtures missing")?,
    );
    let floors_path = PathBuf::from(
        std::env::var_os("FF_DIARIZATION_FLOORS").context("diarization floors missing")?,
    );
    let floors: Value = serde_json::from_slice(&std::fs::read(floors_path)?)?;
    ensure!(
        floors["status"] == "FROZEN",
        "diarization references are not frozen"
    );
    let device = Device::new(0)?;
    let mut engine = Diarization::load(&model, &device)?;
    let bounded = root.join("bounded-CPU-r2");
    let hidden = engine.spec.hidden as usize;
    let speakers = engine.spec.speakers as usize;
    let factor = engine.spec.factor as usize;
    let cache_frames = engine.spec.cache.frames as usize;
    let streaming = ChunkConfig {
        frames: 9,
        right: 4,
        fifo: engine.spec.cache.fifo,
        update: engine.spec.cache.update,
    };
    let cases = [
        ("empty", false),
        ("fifo_exact264", false),
        ("fifo_overflow_first", false),
        ("cache_first_compression", false),
        ("cache_already_compressed", false),
        ("offline_first", true),
        ("offline_full", true),
        ("masked_tail", false),
    ];
    let mut defects = 0;
    for (case, offline) in cases {
        let config = if offline {
            engine.spec.offline
        } else {
            streaming
        };
        for batch_size in [1usize, 2usize] {
            let path = bounded.join(format!("cache/{case}-b{batch_size}.safetensors"));
            let bytes = std::fs::read(&path)?;
            let fixture = SafeTensors::deserialize(&bytes)?;
            let input_embeds = read_f32(&fixture, "input_embeds")?;
            let input_logits = read_f32(&fixture, "input_logits")?;
            let input_mask = read_bool(&fixture, "input_mask")?;
            let num_chunk_frames = read_i64(&fixture, "num_chunk_frames")?[0] as usize;
            let rows = input_mask.len() / batch_size;
            ensure!(
                batch_size > 0
                    && input_mask.len().is_multiple_of(batch_size)
                    && input_embeds.len() == batch_size * rows * hidden
                    && input_logits.len() == batch_size * rows * factor * speakers,
                "cache fixture extent"
            );
            let after_embeds = read_f32(&fixture, "after.embeds")?;
            let after_fifo = read_f32(&fixture, "after.fifo")?;
            let after_probs = read_f32(&fixture, "after.probs")?;
            let after_cache = read_i64(&fixture, "after.num_cache_frames")?[0];
            let after_fifo_len = read_i64(&fixture, "after.num_fifo_frames")?[0];
            let after_compressed = read_i64(&fixture, "after.is_compressed")?[0];
            let after_initialized = read_i64(&fixture, "after.is_initialized")?[0];
            let mut updates = Vec::new();
            for stream in 0..batch_size {
                let before =
                    before_snapshot(&fixture, stream, batch_size, cache_frames, hidden, config)?;
                let other = (stream == 1).then(|| engine.snapshot(0)).transpose()?;
                engine.configure(stream, config)?;
                engine.restore(stream, &before)?;
                let update = engine.update_cache(
                    stream,
                    config,
                    batch_f32(&input_embeds, stream, batch_size)?,
                    batch_f32(&input_logits, stream, batch_size)?,
                    batch_bool(&input_mask, stream, batch_size)?,
                    num_chunk_frames,
                )?;
                updates.push(update);
                if let Some(other) = other {
                    let peer = engine.snapshot(0)?;
                    defects += usize::from(
                        (peer.cache_len, peer.fifo_len, peer.compressed)
                            != (other.cache_len, other.fifo_len, other.compressed)
                            || peer.cache != other.cache
                            || peer.fifo != other.fifo
                            || peer.probs != other.probs,
                    );
                }
                let snapshot = engine.snapshot(stream)?;
                let prefix = format!("cache/{case}-b{batch_size}.safetensors");
                if !measure(
                    &format!("{prefix}/after.embeds"),
                    batch_f32(&after_embeds, stream, batch_size)?,
                    &snapshot.cache,
                    &floors,
                )? {
                    defects += 1;
                }
                if !measure(
                    &format!("{prefix}/after.fifo"),
                    batch_f32(&after_fifo, stream, batch_size)?,
                    &snapshot.fifo[..config.fifo as usize * hidden],
                    &floors,
                )? {
                    defects += 1;
                }
                if !measure(
                    &format!("{prefix}/after.probs"),
                    batch_f32(&after_probs, stream, batch_size)?,
                    &snapshot.probs,
                    &floors,
                )? {
                    defects += 1;
                }
                let (cache_len, fifo_len, compressed) = engine.state_counters(stream);
                if !exact_i64(
                    &format!("{prefix}/after.counters"),
                    &[
                        after_cache,
                        after_fifo_len,
                        after_compressed,
                        after_initialized,
                    ],
                    &[
                        cache_len as i64,
                        fifo_len as i64,
                        i64::from(compressed),
                        i64::from(snapshot.initialized),
                    ],
                ) {
                    defects += 1;
                }
            }
            let compression = format!("cache/{case}-b{batch_size}/compression-0.safetensors");
            let compression_path = bounded.join(&compression);
            if compression_path.exists() {
                for (stream, update) in updates.iter().enumerate() {
                    let update = update.as_ref().context("missing native compression")?;
                    let context = CompressionContext {
                        path: &compression_path,
                        cell_prefix: &compression,
                        batch: stream,
                        batch_size,
                        floors: &floors,
                        relaxed: false,
                    };
                    defects += compression_compare(update, &context)?;
                }
            } else {
                ensure!(
                    updates.iter().all(Option::is_none),
                    "unexpected native compression"
                );
            }
            if case == "fifo_overflow_first" && batch_size == 1 {
                let control_path = bounded.join("controls/fifo-pop-from-1.safetensors");
                let control_bytes = std::fs::read(&control_path)?;
                let control = SafeTensors::deserialize(&control_bytes)?;
                let control_embeds = read_f32(&control, "embeds")?;
                let mut mutant = input_embeds.clone();
                let start = 0;
                let stop = start + control_embeds.len();
                ensure!(stop <= mutant.len(), "FIFO control extent");
                mutant[start..stop].copy_from_slice(&control_embeds);
                let before = before_snapshot(&fixture, 0, 1, cache_frames, hidden, config)?;
                engine.configure(0, config)?;
                engine.restore(0, &before)?;
                engine.update_cache(
                    0,
                    config,
                    &mutant,
                    batch_f32(&input_logits, 0, 1)?,
                    batch_bool(&input_mask, 0, 1)?,
                    num_chunk_frames,
                )?;
                let snapshot = engine.snapshot(0)?;
                let expected = batch_f32(&after_embeds, 0, 1)?;
                let mismatches = expected
                    .iter()
                    .zip(&snapshot.cache)
                    .filter(|(left, right)| left.to_bits() != right.to_bits())
                    .count();
                let detected = mismatches > 0;
                println!(
                    "DIARIZATION_FIFO_CONTROL case=fifo_overflow_first mismatches={mismatches} {}",
                    if detected { "PASS" } else { "DEFECT" }
                );
                defects += usize::from(!detected);
            }
        }
    }
    let verdict = if defects == 0 { "PASS" } else { "DEFECT" };
    println!("DIARIZATION_M2_CACHE_GATE {verdict} cases=16 defects={defects}");
    ensure!(
        defects == 0,
        "diarization speaker cache has {defects} DEFECTs"
    );
    Ok(())
}

#[test]
#[ignore = "requires GPU lease and external fixtures"]
fn diarization_offline_grows_input_buffers_for_long_recording() -> Result<()> {
    let model = PathBuf::from(
        std::env::var_os("FF_DIARIZATION_MODEL").context("diarization model missing")?,
    );
    let device = Device::new(0)?;
    let mut engine = Diarization::load(&model, &device)?;
    let mel_bins = engine.spec.mel.mel_bins as usize;
    let factor = engine.spec.factor as usize;
    let speakers = engine.spec.speakers as usize;
    let config = engine.spec.offline;
    let short_frames = (config.frames + config.right) as usize * factor;
    let long_frames = 40_007;
    ensure!(
        long_frames > 40_000
            && short_frames < long_frames
            && long_frames.div_ceil(factor) > engine.spec.max_positions as usize,
        "long-recording control does not exceed the setup capacity"
    );
    let mut features = vec![0.0f32; long_frames * mel_bins];
    for (frame, row) in features.chunks_mut(mel_bins).enumerate() {
        for (bin, value) in row.iter_mut().enumerate() {
            let signal = (frame * 7 + bin * 13 + (frame / 19) * 23 + (bin / 29) * 31) % 37;
            *value = signal as f32 / 37.0 - 0.5;
        }
    }
    // padding prefix: 40,000 valid frames plus a 7-frame padded tail
    let mask: Vec<bool> = (0..long_frames).map(|frame| frame < 40_000).collect();
    let short_features = features[..short_frames * mel_bins].to_vec();
    let short_mask = mask[..short_frames].to_vec();
    let first_window = config.frames as usize * factor * speakers;
    engine.reset_calls();
    let (short_logits, _) = engine.offline(&short_features, &short_mask, 0)?;
    ensure!(
        engine.call_counts().0 == 1,
        "diarization short clip embedded more than once"
    );
    engine.reset_calls();
    let (long_logits, _) = engine.offline(&features, &mask, 0)?;
    let windows = long_frames
        .div_ceil(factor)
        .div_ceil(config.frames as usize);
    ensure!(
        engine.call_counts() == (1, windows as u64),
        "diarization long recording changed the embedding call count"
    );
    ensure!(
        short_logits.len() == short_frames * speakers
            && long_logits.len() == long_frames * speakers,
        "diarization long recording logits extent"
    );
    ensure!(
        short_logits
            .iter()
            .chain(&long_logits)
            .all(|value| value.is_finite()),
        "diarization long recording produced non-finite logits"
    );
    let (max_abs, _) = crate::verify::max_abs_rmse(
        "diarization.long.first_window",
        &short_logits[..first_window],
        &long_logits[..first_window],
    )?;
    let mut bit_count = 0u64;
    for (short, long) in short_logits[..first_window]
        .iter()
        .zip(&long_logits[..first_window])
    {
        bit_count += u64::from((short.to_bits() ^ long.to_bits()).count_ones());
    }
    println!(
        "DIARIZATION_LONG_RECORDING_CELL cell=first_window/logits max_abs={max_abs:e} bit_count={bit_count}"
    );
    for (index, (short, long)) in short_logits[..first_window]
        .iter()
        .zip(&long_logits[..first_window])
        .enumerate()
    {
        ensure!(
            short.to_bits() == long.to_bits(),
            "diarization long recording first window differs at logit {index}"
        );
    }
    let mut wrong_features = short_features.clone();
    wrong_features[..mel_bins]
        .copy_from_slice(&features[short_frames * mel_bins..(short_frames + 1) * mel_bins]);
    engine.reset_calls();
    let (wrong_logits, _) = engine.offline(&wrong_features, &short_mask, 0)?;
    let differs = wrong_logits[..first_window]
        .iter()
        .zip(&short_logits[..first_window])
        .any(|(left, right)| left.to_bits() != right.to_bits());
    ensure!(
        differs,
        "diarization first window ignored a perturbed leading frame"
    );
    println!(
        "DIARIZATION_LONG_RECORDING_GATE PASS frames={long_frames} windows={windows} first_window_logits={first_window} embedding_calls=1 negative_control=true"
    );
    Ok(())
}

#[test]
#[ignore = "requires GPU lease and external fixtures"]
fn diarization_streaming_matches_frozen_reference() -> Result<()> {
    let model = PathBuf::from(
        std::env::var_os("FF_DIARIZATION_MODEL").context("diarization model missing")?,
    );
    let root = PathBuf::from(
        std::env::var_os("FF_DIARIZATION_FIXTURES").context("diarization fixtures missing")?,
    );
    let floors_path = PathBuf::from(
        std::env::var_os("FF_DIARIZATION_FLOORS").context("diarization floors missing")?,
    );
    let floors: Value = serde_json::from_slice(&std::fs::read(floors_path)?)?;
    ensure!(
        floors["status"] == "FROZEN",
        "diarization references are not frozen"
    );
    let device = Device::new(0)?;
    let mut engine = Diarization::load(&model, &device)?;
    let media = root.join("media-CPU-r2");
    let speakers = engine.spec.speakers as usize;
    let factor = engine.spec.factor as usize;
    let meeting_wave = read_wave(&root.join("inputs/meeting.wav"))?;
    let swap_wave = read_wave(&root.join("inputs/arrival-swap.wav"))?;
    let modes = [
        "offline",
        "low_latency",
        "very_low_latency",
        "ultra_low_latency",
    ];
    let mut defects = 0;
    let mut outputs: Vec<(&str, &str, Vec<f32>)> = Vec::new();
    for clip in ["meeting", "arrival-swap"] {
        let wave = if clip == "meeting" {
            &meeting_wave
        } else {
            &swap_wave
        };
        for mode in modes {
            let label = format!("{clip}-{mode}");
            let steps: Value = serde_json::from_slice(&std::fs::read(
                media.join(format!("media/{label}-steps.json")),
            )?)?;
            let config = if mode == "offline" {
                engine.spec.offline
            } else {
                let pair = engine
                    .spec
                    .modes
                    .get(mode)
                    .context("missing streaming mode")?;
                ChunkConfig {
                    frames: pair[0],
                    right: pair[1],
                    fifo: engine.spec.cache.fifo,
                    update: engine.spec.cache.update,
                }
            };
            engine.reset_calls();
            let mut logits = Vec::new();
            let mut updates = Vec::new();
            if mode == "offline" {
                let frontend = media.join(format!("frontend/{clip}-offline.safetensors"));
                let bytes = std::fs::read(&frontend)?;
                let feature_file = SafeTensors::deserialize(&bytes)?;
                let features = read_f32(&feature_file, "features")?;
                let mask = read_bool(&feature_file, "mask")?;
                let (offline_logits, offline_updates) = engine.offline(&features, &mask, 0)?;
                logits = offline_logits;
                updates = offline_updates;
            } else {
                engine.configure(0, config)?;
                let step_rows = steps["steps"].as_array().context("missing step records")?;
                let step_mel = config.frames as usize * factor;
                for (step, record) in step_rows.iter().enumerate() {
                    let mel_index = step * step_mel;
                    let (features, mask, last) = crate::diarization::stream_frontend_step(
                        &engine, wave, step, config, mel_index,
                    )?;
                    let expected_last =
                        record["last"].as_bool().context("missing step last flag")?;
                    if !exact_bool(
                        &format!("media/{label}-step{step}/last"),
                        &[expected_last],
                        &[last],
                    ) {
                        defects += 1;
                    }
                    if step == 0 || step == 1 || last {
                        let frontend =
                            media.join(format!("frontend/{label}-step{step}.safetensors"));
                        let bytes = std::fs::read(&frontend)?;
                        let feature_file = SafeTensors::deserialize(&bytes)?;
                        let expected_features = read_f32(&feature_file, "features")?;
                        let expected_mask = read_bool(&feature_file, "mask")?;
                        if !measure(
                            &format!("frontend/{label}-step{step}.safetensors/features"),
                            &expected_features,
                            &features,
                            &floors,
                        )? {
                            defects += 1;
                        }
                        if !exact_bool(
                            &format!("frontend/{label}-step{step}.safetensors/mask"),
                            &expected_mask,
                            &mask,
                        ) {
                            defects += 1;
                        }
                    }
                    let before = engine.snapshot(0)?;
                    let profile_step = clip == "meeting" && mode == "low_latency" && step < 30;
                    let (step_logits, update) = {
                        if profile_step {
                            engine.stream.synchronize()?;
                        }
                        let _range = crate::backend::cuda::profile::Range::new(
                            profile_step,
                            if step < 29 {
                                c"diarization.fifo"
                            } else {
                                c"diarization.pop"
                            },
                        );
                        let result = engine.stream_step(&features, &mask, config, last, 0)?;
                        if profile_step {
                            engine.stream.synchronize()?;
                        }
                        result
                    };
                    if let Some(update) = update {
                        updates.push(update);
                    }
                    let feature_frames = record["feature_frames"]
                        .as_u64()
                        .context("missing feature_frames")?
                        as usize;
                    let valid_frames = record["valid_frames"]
                        .as_u64()
                        .context("missing valid_frames")?
                        as usize;
                    let logit_frames = record["logit_frames"]
                        .as_u64()
                        .context("missing logit_frames")?
                        as usize;
                    let cache = record["cache"].as_u64().context("missing cache counter")? as usize;
                    let fifo = record["fifo"].as_u64().context("missing fifo counter")? as usize;
                    let compressed = record["compressed"]
                        .as_bool()
                        .context("missing compressed flag")?;
                    let (native_cache, native_fifo, native_compressed) = engine.state_counters(0);
                    if !exact_i64(
                        &format!("media/{label}-step{step}/counters"),
                        &[
                            feature_frames as i64,
                            valid_frames as i64,
                            logit_frames as i64,
                            cache as i64,
                            fifo as i64,
                            i64::from(compressed),
                        ],
                        &[
                            mask.len() as i64,
                            mask.iter().filter(|flag| **flag).count() as i64,
                            (step_logits.len() / speakers) as i64,
                            native_cache as i64,
                            native_fifo as i64,
                            i64::from(native_compressed),
                        ],
                    ) {
                        defects += 1;
                    }
                    if step == 61 && clip == "meeting" && mode == "low_latency" {
                        let after = engine.snapshot(0)?;
                        engine.restore(0, &before)?;
                        let (repeat_logits, _) =
                            engine.stream_step(&features, &mask, config, last, 0)?;
                        let repeat = engine.snapshot(0)?;
                        let equal = repeat_logits == step_logits
                            && repeat.cache == after.cache
                            && repeat.fifo == after.fifo
                            && repeat.probs == after.probs;
                        println!(
                            "DIARIZATION_SERIALIZATION_REPEAT {}",
                            if equal { "PASS" } else { "DEFECT" }
                        );
                        defects += usize::from(!equal);
                        engine.restore(0, &after)?;
                    }
                    logits.extend_from_slice(&step_logits);
                    if last {
                        break;
                    }
                }
            }
            let expected_logits = media.join(format!("media/{label}.safetensors"));
            let bytes = std::fs::read(&expected_logits)?;
            let logits_file = SafeTensors::deserialize(&bytes)?;
            let expected = read_f32(&logits_file, "logits")?;
            if !measure(
                &format!("media/{label}.safetensors/logits"),
                &expected,
                &logits,
                &floors,
            )? {
                defects += 1;
            }
            outputs.push((clip, mode, logits.clone()));
            let compression_count = steps["compressions"]
                .as_u64()
                .context("missing compression count")? as usize;
            if !exact_i64(
                &format!("media/{label}/compression_count"),
                &[compression_count as i64],
                &[updates.len() as i64],
            ) {
                defects += 1;
            }
            for (number, update) in updates.iter().enumerate() {
                let prefix = format!("media/{label}/compression-{number}.safetensors");
                let path = media.join(&prefix);
                let relaxed = tie_relaxed(&floors, &format!("media/{label}"), number)?;
                let context = CompressionContext {
                    path: &path,
                    cell_prefix: &prefix,
                    batch: 0,
                    batch_size: 1,
                    floors: &floors,
                    relaxed,
                };
                defects += compression_compare(update, &context)?;
            }
            if mode != "offline" {
                let final_path = media.join(format!("media/{label}-final-state.safetensors"));
                let bytes = std::fs::read(&final_path)?;
                let final_file = SafeTensors::deserialize(&bytes)?;
                let snapshot = engine.snapshot(0)?;
                for (name, candidate) in [
                    ("embeds", &snapshot.cache),
                    ("fifo", &snapshot.fifo),
                    ("probs", &snapshot.probs),
                ] {
                    let expected = read_f32(&final_file, name)?;
                    if !measure(
                        &format!("media/{label}-final-state.safetensors/{name}"),
                        &expected,
                        candidate,
                        &floors,
                    )? {
                        defects += 1;
                    }
                }
                let cache = read_i64(&final_file, "num_cache_frames")?[0];
                let fifo = read_i64(&final_file, "num_fifo_frames")?[0];
                let compressed = read_i64(&final_file, "is_compressed")?[0];
                let initialized = read_i64(&final_file, "is_initialized")?[0];
                let (native_cache, native_fifo, native_compressed) = engine.state_counters(0);
                if !exact_i64(
                    &format!("media/{label}-final-state.safetensors/counters"),
                    &[cache, fifo, compressed, initialized],
                    &[
                        native_cache as i64,
                        native_fifo as i64,
                        i64::from(native_compressed),
                        i64::from(snapshot.initialized),
                    ],
                ) {
                    defects += 1;
                }
            }
            let expected_calls = &steps["calls"];
            let (embedding, audio_tower) = engine.call_counts();
            if !exact_i64(
                &format!("media/{label}/calls"),
                &[
                    expected_calls["embedding"]
                        .as_u64()
                        .context("missing embedding calls")? as i64,
                    expected_calls["audio_tower"]
                        .as_u64()
                        .context("missing audio_tower calls")? as i64,
                ],
                &[embedding as i64, audio_tower as i64],
            ) {
                defects += 1;
            }
        }
    }
    for mode in modes {
        let left = outputs
            .iter()
            .find(|(clip, candidate, _)| *clip == "meeting" && *candidate == mode)
            .context("missing meeting output")?;
        let right = outputs
            .iter()
            .find(|(clip, candidate, _)| *clip == "arrival-swap" && *candidate == mode)
            .context("missing arrival-swap output")?;
        let cell = format!("media/meeting-{mode}.safetensors/logits");
        let tau = &floors["metrics"][cell]["tau"];
        let max_tau = tau["max_abs"]
            .as_f64()
            .context("missing frozen max_abs tau")?;
        let rmse_tau = tau["rmse"].as_f64().context("missing frozen rmse tau")?;
        let (maximum, rmse) =
            crate::verify::max_abs_rmse(&format!("diarization.arrival.{mode}"), &left.2, &right.2)?;
        let detected = left.2 != right.2 && maximum > 10.0 * max_tau && rmse > 10.0 * rmse_tau;
        println!(
            "DIARIZATION_ARRIVAL_CONTROL mode={mode} max_abs={maximum:e} rmse={rmse:e} nonidentical={} {}",
            left.2 != right.2,
            if detected { "PASS" } else { "DEFECT" }
        );
        defects += usize::from(!detected);
    }
    let meeting_features = {
        let path = media.join("frontend/meeting-offline.safetensors");
        let bytes = std::fs::read(&path)?;
        let fixture = SafeTensors::deserialize(&bytes)?;
        (
            read_f32(&fixture, "features")?,
            read_bool(&fixture, "mask")?,
        )
    };
    let swap_features = {
        let path = media.join("frontend/arrival-swap-offline.safetensors");
        let bytes = std::fs::read(&path)?;
        let fixture = SafeTensors::deserialize(&bytes)?;
        (
            read_f32(&fixture, "features")?,
            read_bool(&fixture, "mask")?,
        )
    };
    let (meeting_b2, meeting_updates) =
        engine.offline(&meeting_features.0, &meeting_features.1, 0)?;
    let (swap_b2, swap_updates) = engine.offline(&swap_features.0, &swap_features.1, 1)?;
    for (clip, candidate) in [("meeting", &meeting_b2), ("arrival-swap", &swap_b2)] {
        let path = media.join(format!("media/{clip}-offline-b2.safetensors"));
        let bytes = std::fs::read(&path)?;
        let fixture = SafeTensors::deserialize(&bytes)?;
        let expected = read_f32(&fixture, "logits")?;
        if !measure(
            &format!("media/{clip}-offline.safetensors/logits"),
            &expected,
            candidate,
            &floors,
        )? {
            defects += 1;
        }
    }
    for (stream, updates) in [meeting_updates, swap_updates].iter().enumerate() {
        for (number, update) in updates.iter().enumerate() {
            let prefix = format!("media/offline-b2/compression-{number}.safetensors");
            let path = media.join(&prefix);
            let relaxed = tie_relaxed(&floors, "media/offline-b2", number)?;
            let context = CompressionContext {
                path: &path,
                cell_prefix: &prefix,
                batch: stream,
                batch_size: 2,
                floors: &floors,
                relaxed,
            };
            defects += compression_compare(update, &context)?;
        }
    }
    let (replay, _) = engine.offline(&meeting_features.0, &meeting_features.1, 0)?;
    let initial = outputs
        .iter()
        .find(|(clip, mode, _)| *clip == "meeting" && *mode == "offline")
        .context("missing initial offline output")?;
    if !exact_bool(
        "media/meeting-offline-reset.safetensors/logits",
        &[replay == initial.2],
        &[true],
    ) {
        defects += 1;
    }
    let verdict = if defects == 0 { "PASS" } else { "DEFECT" };
    println!(
        "DIARIZATION_M2_MEDIA_GATE {verdict} clips=2 modes=4 eager=true b2_isolated=true defects={defects}"
    );
    ensure!(defects == 0, "diarization streaming has {defects} DEFECTs");
    Ok(())
}
