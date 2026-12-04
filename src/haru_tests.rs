use super::*;
use crate::checkpoint::{ExpectedTensor, LoadPolicy, MappedCheckpoint, TensorScope};
use crate::linear_plan::LayerDequantPlan;
use crate::model_spec::{Architecture, LinearFormat};
use safetensors::Dtype;
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A checkpoint of `root` in a directory of its own: the config and every tensor of the
/// census as zeros.
fn write_checkpoint(root: &Value, census: &BTreeMap<String, ExpectedTensor>) -> Result<Scratch> {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "flyingfish-haru-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir)?;
    std::fs::write(dir.join("config.json"), serde_json::to_vec(root)?)?;
    let owned: Vec<(String, Vec<u8>)> = census
        .iter()
        .map(|(name, (dtype, shape, _))| {
            (
                name.clone(),
                vec![0u8; shape.iter().product::<usize>() * dtype.bitsize() / 8],
            )
        })
        .collect();
    let views = owned
        .iter()
        .zip(census.values())
        .map(|((name, data), (dtype, shape, _))| {
            Ok((
                name.as_str(),
                safetensors::tensor::TensorView::new(*dtype, shape.clone(), data)?,
            ))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    safetensors::tensor::serialize_to_file(views, None, &dir.join("model.safetensors"))?;
    Ok(Scratch(dir))
}

/// A Haru config of two backbone layers, two codec strides and two head layers.
fn small() -> Value {
    json!({
        "model_type": "haru",
        "architectures": ["HaruForConditionalGeneration"],
        "dtype": "bfloat16",
        "sample_rate": 8000,
        "frame_samples": 8,
        "frame_rate": 1000.0,
        "latent_dim": 4,
        "pad_token_id": 5,
        "eop_token_id": 6,
        "lm": {
            "model_type": "qwen3_5_text",
            "vocab_size": 100,
            "hidden_size": 64,
            "intermediate_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "hidden_act": "silu",
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "attention_bias": false,
            "attention_dropout": 0.0,
            "attn_output_gate": true,
            "full_attention_interval": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 2,
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 4,
            "linear_num_key_heads": 1,
            "linear_num_value_heads": 2,
            "mamba_ssm_dtype": "float32",
            "partial_rotary_factor": 0.25,
            "rope_parameters": {
                "mrope_interleaved": true,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default"
            },
            "tie_word_embeddings": true,
            "initializer_range": 0.02,
            "eos_token_id": 3
        },
        "codec": {
            "latent_dim": 4,
            "base_channels": 2,
            "ratios": [2, 4],
            "encoder_depths": [1, 1, 2],
            "decoder_depths": [2, 1, 1],
            "norm_eps": 1e-5,
            "latent_std": 0.5
        },
        "head": {
            "hidden_size": 64,
            "latent_dim": 4,
            "num_layers": 2,
            "ffn_ratio": 1.5,
            "norm_eps": 1e-5,
            "interval_embed": 7.0,
            "num_steps": 1,
            "guidance_scale": 1.5,
            "guidance_range": [1.0, 2.0]
        }
    })
}

fn tensor_bytes(census: &BTreeMap<String, ExpectedTensor>) -> usize {
    census.values().fold(0usize, |sum, (dtype, shape, _)| {
        sum + shape.iter().product::<usize>() * dtype.bitsize() / 8
    })
}

#[test]
fn the_census_derives_every_tensor_from_the_config() -> Result<()> {
    let census = HaruConfig::from_value(&small())?.census()?;
    let shape_is = |name: &str, expected: &[usize]| assert_eq!(census[name].1, expected, "{name}");
    assert_eq!(census.len(), 157);
    assert!(census.values().all(|(dtype, _, _)| *dtype == Dtype::BF16));
    assert!(
        census
            .iter()
            .all(
                |(name, (_, _, scope))| (name.starts_with("lm.") && *scope == TensorScope::Text)
                    || (!name.starts_with("lm.") && *scope == TensorScope::Audio)
            )
    );
    assert!(census.keys().all(|name| !name.contains("lm_head")));
    shape_is("lm.embed_tokens.weight", &[100, 64]);
    shape_is("lm.layers.0.linear_attn.in_proj_qkv.weight", &[16, 64]);
    shape_is("lm.layers.1.self_attn.q_proj.weight", &[32, 64]);
    shape_is("user_audio_proj.fc1.weight", &[64, 4]);
    shape_is("model_audio_proj.fc2.weight", &[64, 64]);
    shape_is("latent_scale", &[]);
    shape_is("head.omega_embed.fc1.weight", &[64, 256]);
    shape_is("head.layers.0.ada.weight", &[192, 64]);
    shape_is("head.layers.1.ffn.down_proj.weight", &[64, 96]);
    shape_is("head.latent_proj.weight", &[64, 4]);
    shape_is("head.final.proj.weight", &[4, 64]);
    shape_is("codec.encoder.stem.weight", &[2, 1, 7]);
    shape_is("codec.encoder.stages.1.0.fc1.weight", &[16, 4]);
    shape_is("codec.encoder.stages.2.1.conv.weight", &[8, 1, 7]);
    shape_is("codec.encoder.down.0.weight", &[4, 2, 8]);
    shape_is("codec.encoder.down.1.weight", &[8, 4, 4]);
    shape_is("codec.encoder.head.weight", &[4, 8, 7]);
    shape_is("codec.decoder.stem.weight", &[8, 4, 7]);
    shape_is("codec.decoder.up.0.weight", &[8, 4, 4]);
    shape_is("codec.decoder.up.1.weight", &[4, 2, 8]);
    shape_is("codec.decoder.stages.0.1.conv.weight", &[8, 1, 7]);
    shape_is("codec.decoder.stages.2.0.fc2.weight", &[2, 8]);
    shape_is("codec.decoder.head.weight", &[1, 2, 7]);
    let untied = {
        let mut root = small();
        root["lm"]["tie_word_embeddings"] = false.into();
        root
    };
    assert!(HaruConfig::from_value(&untied).is_err());
    Ok(())
}

#[test]
fn the_backbone_loads_under_lm_through_the_dense_qwen35_path() -> Result<()> {
    let root = small();
    let census = HaruConfig::from_value(&root)?.census()?;
    let scratch = write_checkpoint(&root, &census)?;
    let spec = ModelSpec::read(&scratch.0)?;
    ensure!(
        spec.architecture == Architecture::Qwen35Text
            && spec.linear_format == LinearFormat::Bf16
            && (spec.hidden, spec.vocab, spec.layers.len()) == (64, 100, 2),
        "the spec of a Haru directory is the backbone's"
    );
    let manifest = MappedCheckpoint::open(&scratch.0)?.manifest(&spec, LoadPolicy::TextOnly)?;
    let loaded = |name: &str| manifest.entries.get(name).is_some_and(|entry| entry.load);
    ensure!(
        loaded("lm.embed_tokens.weight")
            && loaded("lm.norm.weight")
            && loaded("lm.layers.1.self_attn.q_proj.weight")
            && !manifest.entries.contains_key("lm_head.weight"),
        "the backbone's tensors are the loaded ones"
    );
    ensure!(
        manifest
            .entries
            .iter()
            .filter(|(name, _)| !name.starts_with("lm."))
            .all(|(_, entry)| entry.scope == TensorScope::Audio && !entry.load)
            && manifest.entries.len() == census.len(),
        "the audio side is known and stays in the file"
    );
    let (layer, role) = {
        let entry = &manifest.entries["lm.layers.1.self_attn.q_proj.weight"];
        (entry.layer, entry.role.as_str())
    };
    ensure!(
        layer == Some(1) && role == "self_attn.q_proj.weight",
        "layer {layer:?} and role {role} of an attention projection"
    );
    for layer in 0..spec.layers.len() as u32 {
        let plan = LayerDequantPlan::from_manifest(&manifest, layer, LinearFormat::Bf16)?;
        ensure!(
            plan.prefix == format!("lm.layers.{layer}."),
            "layer {layer} takes the prefix {}",
            plan.prefix
        );
    }
    Ok(())
}

/// One module as a line: its kind, channels, kernel, stride, context and rows a frame.
fn codec_line(module: &CodecModule) -> (CodecModuleKind, (u32, u32), u32, u32, u32, u64) {
    (
        module.kind,
        module.channels,
        module.kernel,
        module.stride,
        module.context,
        module.rows,
    )
}

#[test]
fn the_codec_modules_follow_the_published_order_and_names() -> Result<()> {
    let config = HaruConfig::from_value(&small())?;
    for field in ["pad_token_id", "eop_token_id"] {
        let mut bad = small();
        bad[field] = json!(config.lm.vocab);
        assert!(
            HaruConfig::from_value(&bad).is_err(),
            "{field} at vocab must be rejected"
        );
    }
    let census = config.census()?;
    let encoder = config.codec.encoder_modules(config.latent_dim);
    let decoder = config.codec.decoder_modules(config.latent_dim);
    let names = |modules: &[CodecModule]| -> Vec<String> {
        modules
            .iter()
            .map(|module| {
                module
                    .name
                    .strip_prefix("codec.")
                    .unwrap_or(&module.name)
                    .to_owned()
            })
            .collect()
    };
    assert_eq!(
        names(&encoder),
        [
            "encoder.stem",
            "encoder.stages.0.0",
            "encoder.down.0",
            "encoder.stages.1.0",
            "encoder.down.1",
            "encoder.stages.2.0",
            "encoder.stages.2.1",
            "encoder.head",
        ]
    );
    assert_eq!(
        names(&decoder),
        [
            "decoder.stem",
            "decoder.stages.0.0",
            "decoder.stages.0.1",
            "decoder.up.0",
            "decoder.stages.1.0",
            "decoder.up.1",
            "decoder.stages.2.0",
            "decoder.head",
        ]
    );
    use CodecModuleKind::{Block, Conv, Transpose};
    // The encoder strides down by the ratios in reverse, 4 then 2; the decoder strides up by
    // them as listed, 2 then 4.
    assert_eq!(
        encoder.iter().map(codec_line).collect::<Vec<_>>(),
        [
            (Conv, (1, 2), 7, 1, 6, 8),
            (Block, (2, 2), 7, 1, 6, 8),
            (Conv, (2, 4), 8, 4, 4, 2),
            (Block, (4, 4), 7, 1, 6, 2),
            (Conv, (4, 8), 4, 2, 2, 1),
            (Block, (8, 8), 7, 1, 6, 1),
            (Block, (8, 8), 7, 1, 6, 1),
            (Conv, (8, 4), 7, 1, 6, 1),
        ]
    );
    assert_eq!(
        decoder.iter().map(codec_line).collect::<Vec<_>>(),
        [
            (Conv, (4, 8), 7, 1, 6, 1),
            (Block, (8, 8), 7, 1, 6, 1),
            (Block, (8, 8), 7, 1, 6, 1),
            (Transpose, (8, 4), 4, 2, 2, 2),
            (Block, (4, 4), 7, 1, 6, 2),
            (Transpose, (4, 2), 8, 4, 4, 8),
            (Block, (2, 2), 7, 1, 6, 8),
            (Conv, (2, 1), 7, 1, 6, 8),
        ]
    );
    ensure!(
        encoder.last().is_some_and(|module| module.rows == 1)
            && decoder
                .last()
                .is_some_and(|module| module.rows == config.codec.frame_samples()),
        "a frame leaves one latent row in the encoder and one frame of rows in the decoder"
    );
    let mut covered = BTreeSet::new();
    for module in encoder.iter().chain(&decoder) {
        for (name, shape) in module.tensors() {
            assert_eq!(
                census.get(&name).map(|(_, shape, _)| shape),
                Some(&shape),
                "{name}"
            );
            covered.insert(name);
        }
    }
    let published = census
        .keys()
        .filter(|name| name.starts_with("codec."))
        .cloned()
        .collect::<BTreeSet<_>>();
    assert_eq!(covered, published, "the codec's tensors of the census");
    Ok(())
}

#[test]
fn the_codec_index_functions_match_a_scatter_form() {
    // A strided causal convolution: 3 channels, kernel 4, stride 2, 3 output rows over an
    // input of 2 + 6 rows.
    let (channels, kernel, stride, rows) = (3usize, 4usize, 2usize, 3usize);
    let input_rows = kernel - stride + rows * stride;
    let value = |row: usize, c: usize| (row * 7 + c * 3 + 1) as i64;
    for t in 0..rows {
        for c in 0..channels {
            let gather: i64 = (0..kernel)
                .map(|k| {
                    value(
                        conv_source_row(t as u64, k as u32, stride as u32) as usize,
                        c,
                    )
                })
                .sum();
            let scatter: i64 = (0..input_rows)
                .flat_map(|row| {
                    (0..kernel).filter_map(move |k| {
                        let start = row as i64 - k as i64;
                        (start >= 0
                            && start % stride as i64 == 0
                            && start == t as i64 * stride as i64)
                            .then(|| value(row, c))
                    })
                })
                .sum();
            assert_eq!(gather, scatter, "output row {t}, channel {c}");
        }
    }
    let start = conv_state_start(rows as u64, stride as u32);
    assert_eq!(
        (start, input_rows as u64 - start),
        ((rows * stride) as u64, (kernel - stride) as u64)
    );
    // The overlap transposed convolution: 2 input channels, 3 output channels, stride 3,
    // 2 input rows, kernel 6.
    let (in_dim, out_dim, stride, rows) = (2usize, 3usize, 3usize, 2usize);
    let kernel = 2 * stride;
    let weight = |c: usize, o: usize, k: usize| (c * 11 + o * 5 + k + 1) as i64;
    let input = |t: usize, c: usize| (t * 3 + c * 2 + 5) as i64;
    for t in 0..rows * stride + stride {
        for o in 0..out_dim {
            let gather: i64 = transpose_taps(t as u64, stride as u32)
                .into_iter()
                .filter(|&(_, row)| row >= 0 && (row as usize) < rows)
                .map(|(k, row)| {
                    (0..in_dim)
                        .map(|c| input(row as usize, c) * weight(c, o, k as usize))
                        .sum::<i64>()
                })
                .sum();
            let scatter: i64 = (0..rows)
                .flat_map(|row| {
                    (0..kernel)
                        .filter(move |&k| row * stride + k == t)
                        .map(move |k| {
                            (0..in_dim)
                                .map(|c| input(row, c) * weight(c, o, k))
                                .sum::<i64>()
                        })
                })
                .sum();
            assert_eq!(gather, scatter, "position {t}, output channel {o}");
        }
    }
    // The first `stride` positions read input row 0 alone; the state's positions read the
    // last input row through the taps `stride..2 * stride` alone.
    assert_eq!(transpose_taps(0, 3), [(0, 0), (3, -1)]);
    assert_eq!(transpose_taps(3, 3), [(0, 1), (3, 0)]);
    assert_eq!(transpose_taps(rows as u64 * 3 + 1, 3), [(1, 2), (4, 1)]);
}

/// A tokenizer whose tokens are the bytes of its text: the byte-level alphabet, one token a byte.
fn byte_tokenizer() -> Result<tokenizers::Tokenizer> {
    let mut alphabet = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .collect::<Vec<_>>();
    alphabet.sort_unstable();
    let vocab: tokenizers::models::bpe::Vocab = alphabet
        .into_iter()
        .enumerate()
        .map(|(id, character)| Ok((character.to_string(), u32::try_from(id)?)))
        .collect::<Result<_>>()?;
    let model = tokenizers::models::bpe::BPE::builder()
        .vocab_and_merges(vocab, Vec::new())
        .build()
        .map_err(|error| anyhow!("fixture model: {error}"))?;
    let mut tokenizer = tokenizers::Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(
        tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, false, false),
    ));
    tokenizer.with_decoder(Some(
        tokenizers::pre_tokenizers::byte_level::ByteLevel::default(),
    ));
    Ok(tokenizer)
}

/// The published cases of the publisher's sampling tests: the penalty of a repeat, its growth
/// and its cap, the state's exempt tokens and bounded history, the text stream's space and its
/// held characters.
#[test]
fn the_dry_penalties_and_the_text_stream_follow_the_published_rules() -> Result<()> {
    let rule = DryRule::PUBLISHED;
    let first = (0.8 * 1.75_f64.powf(1.0)) as f32;
    assert_eq!(dry_penalties(&[1, 2, 3, 1, 2], &rule), vec![(3_u32, first)]);
    assert!(dry_penalties(&[1, 2, 3, 4], &rule).is_empty());
    assert!(dry_penalties(&[], &rule).is_empty());
    let capped = DryRule {
        max_penalty: 5.0,
        ..rule
    };
    assert_eq!(
        dry_penalties(&[7, 8, 9, 8], &capped),
        vec![(9_u32, 0.8)],
        "a match of the allowed length is a repeat"
    );
    let second = (0.8 * 1.75_f64.powf(2.0)) as f32;
    assert_eq!(
        dry_penalties(&[6, 7, 8, 9, 6, 7, 8], &capped),
        vec![(9_u32, second)]
    );
    let twice = (0..20).chain(0..20).collect::<Vec<_>>();
    assert_eq!(dry_penalties(&twice, &capped), vec![(0_u32, 5.0)]);

    let short = DryRule {
        lookback: 4,
        max_match_length: 2,
        ..rule
    };
    let mut state = DryState::new(short, [0]);
    for token in [1, 0, 2, 0, 3, 1, 2] {
        state.update(token);
    }
    assert_eq!(
        state.history(),
        &[1, 2, 3, 1, 2][..],
        "an exempt token stays out of the history"
    );
    assert_eq!(state.penalties(), [(3_u32, first)].as_slice());
    for token in 10..30 {
        state.update(token);
    }
    assert_eq!(state.history().len(), short.history_size());

    let tokenizer = Arc::new(byte_tokenizer()?);
    let ids = |text: &str| -> Result<Vec<u32>> {
        Ok(tokenizer
            .encode(text, false)
            .map_err(|error| anyhow!("fixture encode: {error}"))?
            .get_ids()
            .to_vec())
    };
    // Two ids outside the fixture's vocabulary stand for PAD and EOP: they are never decoded.
    let silent = [256, 257];
    let mut stream = TextStream::new(tokenizer.clone(), silent);
    let mut pieces = Vec::new();
    for token in ids("はい")? {
        pieces.push(stream.push(token)?);
    }
    assert_eq!(pieces, ["", "", "は", "", "", "い"]);
    let text = ids("abc")?;
    let tokens = [
        silent[0], silent[1], silent[0], text[0], text[1], silent[1], silent[1], text[2],
    ];
    let mut stream = TextStream::new(tokenizer, silent);
    let mut joined = String::new();
    for token in tokens {
        joined.push_str(&stream.push(token)?);
    }
    assert_eq!(joined, " ab c", "a text token ends the silent run");
    Ok(())
}

/// The frequencies against `10000^(-i / 128)` in F32: one at index 0, decreasing.
#[test]
fn the_scalar_frequencies_span_four_decades() {
    let frequencies = scalar_frequencies();
    assert_eq!(frequencies.len(), SCALAR_FEATURES / 2);
    assert_eq!(frequencies[0], 1.0);
    for (index, &frequency) in frequencies.iter().enumerate() {
        let expected = 10_000f32.powf(-(index as f32) / (SCALAR_FEATURES / 2) as f32);
        assert!(
            (frequency - expected).abs() <= expected * 1e-6,
            "frequency {index}: {frequency} against {expected}"
        );
    }
    assert!(frequencies.windows(2).all(|pair| pair[0] > pair[1]));
}

#[test]
#[ignore = "requires the Haru-4B checkpoint; FF_HARU_MODEL names its directory"]
fn the_census_equals_the_published_checkpoint() -> Result<()> {
    let directory = std::env::var_os("FF_HARU_MODEL").context("FF_HARU_MODEL missing")?;
    let directory = Path::new(&directory);
    let census = HaruConfig::read(directory)?.census()?;
    let checkpoint = MappedCheckpoint::open(directory)?;
    let stored = checkpoint.component_tensors()?;
    let missing: Vec<String> = census
        .keys()
        .filter(|name| !stored.contains_key(*name))
        .cloned()
        .collect();
    let unexpected: Vec<String> = stored
        .keys()
        .filter(|name| !census.contains_key(*name))
        .cloned()
        .collect();
    let differing: Vec<String> = census
        .iter()
        .filter_map(|(name, (dtype, shape, _))| {
            let found = stored.get(name)?;
            (found.dtype != dtype.to_string() || found.shape != *shape).then(|| {
                format!(
                    "{name}: {dtype} {shape:?} against {} {:?}",
                    found.dtype, found.shape
                )
            })
        })
        .collect();
    let first = |names: &[String]| -> Vec<String> { names.iter().take(4).cloned().collect() };
    ensure!(
        missing.is_empty() && unexpected.is_empty() && differing.is_empty(),
        "the Haru census differs from the checkpoint: missing {:?}, unexpected {:?}, dtype or shape {:?}",
        first(&missing),
        first(&unexpected),
        first(&differing)
    );
    let bytes = tensor_bytes(&census);
    let bf16 = census
        .values()
        .filter(|(dtype, _, _)| *dtype == Dtype::BF16)
        .count();
    eprintln!(
        "PASS haru_census tensors={} bf16={bf16} bytes={bytes}",
        census.len()
    );
    Ok(())
}
