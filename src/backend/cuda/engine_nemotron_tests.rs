use super::*;
use anyhow::Context;
use serde_json::Value;
use std::path::PathBuf;

#[test]
#[ignore = "GPU and published Nemotron model"]
fn nemotron_device_chunk_and_prompt_match_diagnostic_rows() -> Result<()> {
    let model = Nemotron::load(
        Path::new(&std::env::var("FF_NEMOTRON_MODEL")?),
        &Device::new(0)?,
    )?;
    let mut host_stream = model.encoder.stream()?;
    let mut device_stream = model.encoder.stream()?;
    let mut previous = None;
    for frames in [25, 32] {
        let mel: Vec<f32> = (0..frames * 128)
            .map(|i| ((i * 17 % 251) as f32 - 125.0) / 31.0)
            .collect();
        let host = {
            let _range = super::super::profile::Range::new(true, c"nemotron.boundary.diagnostic");
            model.encoder.encode_chunk(&mut host_stream, &mel)?
        };
        ensure!(
            host.layer0.len() == 4096
                && host.subsample.len() == 4096
                && host.layer0 != host.subsample
        );
        let (device, packed) = {
            let _range = super::super::profile::Range::new(true, c"nemotron.boundary.resident");
            let device = model
                .encoder
                .encode_chunk_device(&mut device_stream, &mel)?;
            let packed = model.pack_rows(&device, 4)?;
            (device, packed)
        };
        ensure!(host.encoder == model.encoder.stream.clone_dtoh(&device)?);
        let actual = model.encoder.stream.clone_dtoh(&packed)?;
        for (source, result) in host
            .encoder
            .as_chunks::<1024>()
            .0
            .iter()
            .zip(actual.as_chunks::<1152>().0)
        {
            ensure!(source == &result[..1024]);
            for (i, &v) in result[1024..].iter().enumerate() {
                ensure!(v == f32::from(u8::from(i == 101)));
            }
        }
        let stream = &model.encoder.stream;
        let fresh = model.project_rows(&device, 4)?;
        let expected = stream.clone_dtoh(&fresh.projected)?;
        ensure!(expected.len() == 4 * 640 && expected.iter().all(|v| v.is_finite()));
        if let Some((mut buffers, first)) = previous.take() {
            let addresses = |buffers: &PromptProjection| {
                use cudarc::driver::DevicePtr;
                [
                    &buffers.packed,
                    &buffers.up,
                    &buffers.activated,
                    &buffers.conditioned,
                    &buffers.projected,
                ]
                .map(|buffer| buffer.device_ptr(stream).0)
            };
            let before = addresses(&buffers);
            for buffer in [
                &mut buffers.packed,
                &mut buffers.up,
                &mut buffers.activated,
                &mut buffers.conditioned,
                &mut buffers.projected,
            ] {
                stream.memcpy_htod(&vec![f32::NAN; buffer.len()], buffer)?;
            }
            {
                let _range = super::super::profile::Range::new(true, c"nemotron.prompt.reuse");
                model.refill_projection(&device, 4, &mut buffers)?;
            }
            let actual = stream.clone_dtoh(&buffers.projected)?;
            ensure!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            ensure!(before == addresses(&buffers) && first != expected);
        } else {
            let buffers = {
                let _range = super::super::profile::Range::new(true, c"nemotron.prompt.first");
                model.project_rows(&device, 4)?
            };
            ensure!(stream.clone_dtoh(&buffers.projected)? == expected);
            previous = Some((buffers, expected));
        }
        let trimmed = model.pack_rows(&device, 3)?;
        ensure!(model.encoder.stream.clone_dtoh(&trimmed)? == actual[..3 * 1152]);
        ensure!(model.pack_rows(&device, 5).is_err());
    }
    println!("PASS NEMOTRON_DEVICE_BOUNDARY chunks=2 rows=exact prompt=101 valid_prefix=3");
    Ok(())
}

fn fixture_pcm(path: &Path) -> Result<Vec<f32>> {
    let pcm = crate::media::read_wav(std::fs::read(path)?.as_slice(), 16000)?;
    ensure!(pcm.len() == 320000, "Nemotron decode PCM sample count");
    Ok(pcm)
}

fn check_mode(
    model: &Nemotron,
    directory: &Path,
    pcm: &[f32],
    expected: &Value,
    streaming: bool,
    mode: &str,
) -> Result<RnntHypothesis> {
    let hypothesis = model.decode(pcm, streaming)?;
    let expected_tokens: Vec<u32> = expected["tokens"]
        .as_array()
        .context("expected tokens")?
        .iter()
        .map(|value| u32::try_from(value.as_u64().context("token id")?).context("token"))
        .collect::<Result<_>>()?;
    let first_mismatch = hypothesis
        .tokens
        .iter()
        .zip(&expected_tokens)
        .position(|(actual, expected)| actual != expected);
    ensure!(
        hypothesis.tokens == expected_tokens,
        "Nemotron {mode} token mismatch first={first_mismatch:?} actual_len={} expected_len={} actual={:?} expected={:?}",
        hypothesis.tokens.len(),
        expected_tokens.len(),
        first_mismatch.map(|index| hypothesis.tokens[index]),
        first_mismatch.map(|index| expected_tokens[index])
    );
    let expected_emitted: Vec<bool> = expected["emitted"]
        .as_array()
        .context("expected emitted decisions")?
        .iter()
        .map(|value| value.as_bool().context("emitted decision"))
        .collect::<Result<_>>()?;
    ensure!(
        hypothesis.emitted == expected_emitted,
        "Nemotron {mode} blank decision mismatch actual={} expected={}",
        hypothesis.emitted.len(),
        expected_emitted.len()
    );
    let text = crate::tokenizer::decode(directory, &hypothesis.tokens)?;
    ensure!(
        text == expected["text"].as_str().context("expected text")?,
        "Nemotron {mode} text mismatch"
    );
    let margin = hypothesis
        .margins
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .fold(f32::INFINITY, f32::min);
    ensure!(margin.is_finite(), "Nemotron {mode} has no decisions");
    println!(
        "NEMOTRON_DECODE mode={mode} tokens={} decisions={} min_margin={margin:.9e} exact=true",
        hypothesis.tokens.len(),
        hypothesis.margins.len()
    );
    Ok(hypothesis)
}

#[test]
#[ignore = "requires coordinator-granted GPU window and publisher decode fixture"]
fn nemotron_full_and_stream_match_publisher_and_blank_mutant_changes_tokens() -> Result<()> {
    ensure!(
        std::env::var("FF_NEMOTRON_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let directory =
        PathBuf::from(std::env::var_os("FF_NEMOTRON_MODEL").context("FF_NEMOTRON_MODEL missing")?);
    let pcm = fixture_pcm(&PathBuf::from(
        std::env::var_os("FF_NEMOTRON_DECODE_PCM").context("decode PCM missing")?,
    ))?;
    let expected: Value = serde_json::from_slice(&std::fs::read(PathBuf::from(
        std::env::var_os("FF_NEMOTRON_DECODE_FIXTURE").context("decode fixture missing")?,
    ))?)?;
    let device = Device::new(0)?;
    let mut model = Nemotron::load(&directory, &device)?;
    let layout = model.rnnt.decode_stream(&model.encoder)?;
    ensure!(
        layout.allocated_bytes() == 116424 && layout.joint_bytes() == 52352,
        "Nemotron RNNT lane layout bytes {}/{}",
        layout.allocated_bytes(),
        layout.joint_bytes()
    );
    println!(
        "NEMOTRON_RNNT_LAYOUT lanes={} stride={} state_bytes={} joint_bytes={}",
        model.rnnt.config.lanes,
        model.rnnt.config.stride,
        layout.allocated_bytes(),
        layout.joint_bytes()
    );
    let full = check_mode(&model, &directory, &pcm, &expected["full"], false, "full")?;
    check_mode(
        &model,
        &directory,
        &pcm,
        &expected["stream"],
        true,
        "stream",
    )?;
    model.rnnt.config.blank -= 1;
    let mutant = model.decode(&pcm, false)?;
    ensure!(
        mutant.tokens != full.tokens || mutant.emitted != full.emitted,
        "blank-id mutant did not change Nemotron decisions"
    );
    println!(
        "NEMOTRON_DECODE_CONTROL blank={}->{} tokens_changed=true",
        model.rnnt.config.blank + 1,
        model.rnnt.config.blank
    );
    Ok(())
}

#[test]
#[ignore = "requires coordinator-granted GPU window and publisher decode fixture"]
fn nemotron_full_trims_physical_padding() -> Result<()> {
    ensure!(
        std::env::var("FF_NEMOTRON_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let directory =
        PathBuf::from(std::env::var_os("FF_NEMOTRON_MODEL").context("FF_NEMOTRON_MODEL missing")?);
    let pcm = fixture_pcm(&PathBuf::from(
        std::env::var_os("FF_NEMOTRON_DECODE_PCM").context("decode PCM missing")?,
    ))?;
    let expected: Value = serde_json::from_slice(&std::fs::read(PathBuf::from(
        std::env::var_os("FF_NEMOTRON_DECODE_FIXTURE").context("decode fixture missing")?,
    ))?)?;
    let device = Device::new(0)?;
    let model = Nemotron::load(&directory, &device)?;
    check_mode(
        &model,
        &directory,
        &pcm[..15520],
        &expected["boundary"],
        false,
        "boundary",
    )?;
    Ok(())
}

#[test]
#[ignore = "requires coordinator-granted GPU window and publisher decode fixture"]
fn nemotron_stream_stops_after_last_chunk() -> Result<()> {
    ensure!(
        std::env::var("FF_NEMOTRON_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let directory =
        PathBuf::from(std::env::var_os("FF_NEMOTRON_MODEL").context("FF_NEMOTRON_MODEL missing")?);
    let pcm = fixture_pcm(&PathBuf::from(
        std::env::var_os("FF_NEMOTRON_DECODE_PCM").context("decode PCM missing")?,
    ))?;
    let expected: Value = serde_json::from_slice(&std::fs::read(PathBuf::from(
        std::env::var_os("FF_NEMOTRON_DECODE_FIXTURE").context("decode fixture missing")?,
    ))?)?;
    let device = Device::new(0)?;
    let model = Nemotron::load(&directory, &device)?;
    check_mode(
        &model,
        &directory,
        &pcm[..9000],
        &expected["stream_9000"],
        true,
        "stream_9000",
    )?;
    check_mode(
        &model,
        &directory,
        &pcm[..2000],
        &expected["stream_first"],
        true,
        "stream_first",
    )?;
    Ok(())
}
