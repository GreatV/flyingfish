#[test]
fn synthesis_frame_geometry_checks_rates_strides_and_limits() -> anyhow::Result<()> {
    let spec = super::SynSpec {
        flow_layers: 36,
        flow_heads: 32,
        flow_head_dim: 64,
        flow_ff_inner: 8192,
        fourier_dim: 256,
        in_channels: 128,
        condition_dim: 2048,
        rotary_dim: 32,
        cond_hidden: 4096,
        cond_layers: 8,
        cond_out: 2048,
        latent_channels: 128,
        decoder_input: 1024,
        decoder_hidden: 1536,
        upsampling: vec![8, 8, 4, 2],
        input_hop: 960,
        input_rate: 24000,
        output_hop: 512,
        output_rate: 44100,
    };
    spec.validate_geometry()?;
    assert_eq!(
        [
            spec.latent_length(0)?,
            spec.latent_length(25)?,
            spec.latent_length(9000)?
        ],
        [1, 86, 31007]
    );
    assert!(spec.latent_length(usize::MAX).is_err());
    let unit = super::SynSpec {
        input_rate: spec.output_rate,
        input_hop: spec.output_hop,
        ..spec.clone()
    };
    assert_eq!(unit.latent_length(usize::MAX)?, usize::MAX);
    for invalid in [
        super::SynSpec {
            input_hop: 0,
            ..spec.clone()
        },
        super::SynSpec {
            input_rate: 0,
            ..spec.clone()
        },
        super::SynSpec {
            output_hop: 0,
            ..spec.clone()
        },
        super::SynSpec {
            output_rate: 0,
            ..spec.clone()
        },
        super::SynSpec {
            flow_heads: u32::MAX,
            ..spec.clone()
        },
        super::SynSpec {
            in_channels: u32::MAX,
            ..spec.clone()
        },
        super::SynSpec {
            upsampling: vec![8, 8, 4, 0],
            ..spec.clone()
        },
        super::SynSpec {
            upsampling: vec![8, 8, 4, 1],
            ..spec
        },
    ] {
        assert!(invalid.validate_geometry().is_err());
    }
    Ok(())
}
use super::*;
use anyhow::Context;

#[test]
#[ignore = "requires the Music3 checkpoint tokenizer"]
fn prompt_ids_match_publisher_and_detect_dropped_audio_start() -> Result<()> {
    let directory =
        std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let cases: Vec<serde_json::Value> =
        serde_json::from_str(include_str!("../tests/fixtures/music3_prompt.json"))?;
    for case in cases {
        let expected = case["ids"]
            .as_array()
            .context("fixture ids")?
            .iter()
            .map(|value| u32::try_from(value.as_u64().context("fixture id")?).context("id"))
            .collect::<Result<Vec<_>>>()?;
        let actual = prompt_ids(
            &directory,
            case["prompt"].as_str().context("prompt")?,
            case["lyrics"].as_str().context("lyrics")?,
        )?;
        ensure!(
            actual == expected,
            "prompt ids differ on {} expected={expected:?} actual={actual:?}",
            case["name"]
        );
        let split = actual.len() / 2;
        ensure!(actual[0] == actual[split]);
        ensure!(actual[split - 2..split] == actual[split + split - 2..]);
        ensure!(
            actual[split + 1..actual.len() - 2]
                .iter()
                .all(|id| *id == 151654)
        );
        let mutated = case["assembled"]
            .as_str()
            .context("assembled prompt")?
            .replace("<|audio_start|>", "");
        let mutant = crate::tokenizer::encode(
            &directory.join("qwen_7B/qwen3-8B-tokenizer-music"),
            &mutated,
        )?;
        ensure!(
            mutant != actual[..split],
            "dropped audio_start not detected on {}",
            case["name"]
        );
    }
    Ok(())
}

#[test]
fn stereo_interleaving_preserves_channel_order() -> Result<()> {
    let output = Music3Output {
        pcm: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    };
    assert_eq!(output.interleaved()?, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    assert!(Music3Output { pcm: vec![1.0] }.interleaved().is_err());
    Ok(())
}
