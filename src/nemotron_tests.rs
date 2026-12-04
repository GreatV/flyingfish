use super::*;
use crate::parakeet::position_rows_fit;

fn published() -> (Value, Value, Value) {
    let root = serde_json::json!({
        "architectures": ["Nemotron3_5AsrForRNNT"],
        "blank_token_id": 13087,
        "decoder_hidden_size": 640,
        "default_prompt_id": 101,
        "dtype": "float32",
        "durations": [],
        "encoder_config": {
            "activation_dropout": 0.1,
            "attention_bias": false,
            "attention_dropout": 0.1,
            "conv_kernel_size": 9,
            "convolution_bias": false,
            "default_num_lookahead_tokens": 3,
            "dropout": 0.1,
            "dropout_positions": 0.0,
            "hidden_act": "silu",
            "hidden_size": 1024,
            "initializer_range": 0.02,
            "intermediate_size": 4096,
            "layerdrop": 0.1,
            "max_position_embeddings": 5000,
            "model_type": "nemotron_asr_streaming_encoder",
            "num_attention_heads": 8,
            "num_hidden_layers": 24,
            "num_key_value_heads": 8,
            "num_mel_bins": 128,
            "scale_input": false,
            "sliding_window": 57,
            "subsampling_conv_channels": 256,
            "subsampling_conv_kernel_size": 3,
            "subsampling_conv_stride": 2,
            "subsampling_factor": 8,
            "supported_num_lookahead_tokens": [3, 0, 6, 13]
        },
        "hidden_act": "relu",
        "initializer_range": 0.02,
        "is_encoder_decoder": true,
        "max_symbols_per_step": 10,
        "model_type": "nemotron3_5_asr",
        "num_decoder_layers": 2,
        "num_prompts": 128,
        "pad_token_id": 0,
        "prompt_intermediate_size": 2048,
        "transformers_version": "5.13.0.dev0",
        "vocab_size": 13088
    });
    let processor = serde_json::json!({
        "blank_token": "<blank>",
        "default_num_lookahead_tokens": 3,
        "feature_extractor": {
            "feature_extractor_type": "NemotronAsrStreamingFeatureExtractor",
            "feature_size": 128,
            "hop_length": 160,
            "n_fft": 512,
            "padding_side": "right",
            "padding_value": 0.0,
            "preemphasis": 0.97,
            "return_attention_mask": true,
            "sampling_rate": 16000,
            "win_length": 400
        },
        "num_prompts": 128,
        "processor_class": "Nemotron3_5AsrProcessor",
        "prompt_dictionary": {"auto": 101},
        "supported_num_lookahead_tokens": [3, 0, 6, 13]
    });
    let generation = serde_json::json!({
        "_from_model_config": true,
        "decoder_start_token_id": 13087,
        "output_attentions": false,
        "output_hidden_states": false,
        "pad_token_id": 0,
        "transformers_version": "5.13.0.dev0"
    });
    (root, processor, generation)
}

#[test]
fn nemotron_geometry_is_causal_and_chunked() -> Result<()> {
    let (root, processor, generation) = published();
    let spec = NemotronSpec::from_json(&root, &processor, &generation)?;
    let conformer = spec.conformer()?;
    ensure!(
        conformer.layers == 24
            && conformer.hidden == 1024
            && conformer.heads == 8
            && !conformer.attention_bias
            && !conformer.convolution_bias
            && !conformer.conv_batch_norm
            && conformer.prefix == "encoder"
            && conformer.pad_left == 2
            && conformer.pad_right == 1
            && conformer.depthwise_left == 8
            && conformer.linear_in == 4352
            && conformer.chunk_size == 4
            && conformer.left_chunks == 14
            && conformer.max_position == 5000
            && conformer.conv_names
                == [
                    "subsampling.conv_in",
                    "subsampling.layers.0.depthwise_conv",
                    "subsampling.layers.1.depthwise_conv",
                ]
            && conformer.pointwise_names
                == [
                    "subsampling.layers.0.pointwise_conv",
                    "subsampling.layers.1.pointwise_conv",
                ],
        "Nemotron conformer description changed"
    );
    ensure!(
        subsample_rows(16)? == 3
            && subsample_rows(64)? == 9
            && subsample_rows(3000)? == 376
            && subsample_rows(2999)? == 376,
        "causal row counts changed"
    );
    ensure!(
        conv_out(conv_out(conv_out(16, 1, 1)?, 1, 1)?, 1, 1)? == 2
            && conv_out(conv_out(conv_out(64, 1, 1)?, 1, 1)?, 1, 1)? == 8
            && conv_out(conv_out(conv_out(3000, 1, 1)?, 1, 1)?, 1, 1)? == 375,
        "centered row counts changed"
    );
    ensure!(
        position_rows_fit(5000, spec.max_position).is_ok()
            && position_rows_fit(5001, spec.max_position).is_err()
            && position_rows_fit(0, spec.max_position).is_err(),
        "position limit accepted the wrong row count"
    );
    let tensors = spec.expected_tensors()?;
    let elements: usize = tensors
        .values()
        .map(|(_, shape)| shape.iter().copied().product::<usize>())
        .sum();
    ensure!(
        tensors.len() == 655 && elements == 637_997_088,
        "tensor contract census changed: tensors={} elements={elements}",
        tensors.len()
    );
    let mut changed = root.clone();
    changed["encoder_config"]["num_hidden_layers"] = 32.into();
    ensure!(
        NemotronSpec::from_json(&changed, &processor, &generation).is_err(),
        "changed encoder layer count accepted"
    );
    changed["encoder_config"]["num_hidden_layers"] = 24.into();
    changed["architectures"] = serde_json::json!(["ParakeetForRNNT"]);
    ensure!(
        NemotronSpec::from_json(&changed, &processor, &generation).is_err(),
        "changed architecture accepted"
    );
    let mut other_extractor = processor.clone();
    other_extractor["feature_extractor"]["feature_extractor_type"] =
        "ParakeetFeatureExtractor".into();
    ensure!(
        NemotronSpec::from_json(&root, &other_extractor, &generation).is_err(),
        "Parakeet feature extractor accepted"
    );
    Ok(())
}

#[test]
#[ignore = "published checkpoint; set FF_NEMOTRON_MODEL"]
fn nemotron_published_tensor_contract() -> Result<()> {
    let model = std::env::var("FF_NEMOTRON_MODEL").context("FF_NEMOTRON_MODEL missing")?;
    let directory = Path::new(&model);
    let spec = NemotronSpec::read(directory)?;
    let tensors = spec.validate_checkpoint(&MappedCheckpoint::open(directory)?)?;
    ensure!(tensors == 655, "published tensor count changed");
    println!("PASS NEMOTRON_TENSOR_CONTRACT tensors=655 dtypes=native shapes=exact");
    Ok(())
}
