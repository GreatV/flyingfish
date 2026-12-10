//! Published Sophon config documents, parsed by the header contract.

pub const THINKER_CONFIG: &str = r#"{
  "architectures": [
    "DuplexJevVisionForConditionalGeneration"
  ],
  "dtype": "bfloat16",
  "image_token_id": 151655,
  "model_type": "qwen3_vl",
  "text_config": {
    "attention_bias": false,
    "attention_dropout": 0.0,
    "bos_token_id": 151643,
    "dtype": "bfloat16",
    "eos_token_id": 151645,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 5120,
    "initializer_range": 0.02,
    "intermediate_size": 25600,
    "max_position_embeddings": 262144,
    "model_type": "qwen3_vl_text",
    "num_attention_heads": 64,
    "num_hidden_layers": 64,
    "num_key_value_heads": 8,
    "pad_token_id": null,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {
      "mrope_interleaved": true,
      "mrope_section": [
        24,
        20,
        20
      ],
      "rope_theta": 5000000,
      "rope_type": "default"
    },
    "use_cache": true,
    "vocab_size": 151936
  },
  "tie_word_embeddings": false,
  "transformers_version": "5.17.0",
  "video_token_id": 151656,
  "vision_config": {
    "deepstack_visual_indexes": [
      8,
      16,
      24
    ],
    "depth": 27,
    "dtype": "bfloat16",
    "hidden_act": "gelu_pytorch_tanh",
    "hidden_size": 1152,
    "in_channels": 3,
    "initializer_range": 0.02,
    "intermediate_size": 4304,
    "model_type": "qwen3_vl_vision",
    "num_heads": 16,
    "num_position_embeddings": 2304,
    "out_hidden_size": 5120,
    "patch_size": 16,
    "rope_parameters": {
      "rope_theta": 10000.0,
      "rope_type": "axial"
    },
    "spatial_merge_size": 2,
    "temporal_patch_size": 2
  },
  "vision_end_token_id": 151653,
  "vision_start_token_id": 151652,
  "quantization_config": {
    "quant_method": "compressed-tensors",
    "format": "float-quantized",
    "quantization_status": "compressed",
    "config_groups": {
      "group_0": {
        "targets": [
          "Linear"
        ],
        "weights": {
          "num_bits": 8,
          "type": "float",
          "strategy": "channel",
          "symmetric": true,
          "dynamic": false
        },
        "input_activations": {
          "num_bits": 8,
          "type": "float",
          "strategy": "token",
          "symmetric": true,
          "dynamic": true
        }
      }
    },
    "ignore": [
      "re:.*visual.*",
      "re:.*audio_tower.*",
      "re:.*multi_modal_projector.*",
      "re:.*lm_head.*"
    ]
  }
}"#;

pub const THINKER_PREPROCESSOR: &str = r#"{
    "size": {
        "longest_edge": 16777216,
        "shortest_edge": 65536
    },
    "patch_size": 16,
    "temporal_patch_size": 2,
    "merge_size": 2,
    "image_mean": [
        0.5,
        0.5,
        0.5
    ],
    "image_std": [
        0.5,
        0.5,
        0.5
    ],
    "processor_class": "Qwen3VLProcessor",
    "image_processor_type": "Qwen2VLImageProcessorFast"
}"#;

pub const AUDIO_CONFIG: &str = r#"{
  "architectures": [
    "DuplexJevForConditionalGeneration"
  ],
  "audio_token_index": 151669,
  "hidden_size": 4096,
  "ignore_index": -100,
  "initializer_range": 0.02,
  "model_type": "ultravox",
  "norm_init": 0.4,
  "pad_token_id": 151645,
  "projector_act": "swiglu",
  "projector_ln_mid": true,
  "stack_factor": 2,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.51.3",
  "vocab_size": 151936,
  "text_config": {
    "attention_bias": false,
    "attention_dropout": 0.0,
    "bos_token_id": 151643,
    "dtype": "bfloat16",
    "eos_token_id": 151645,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 5120,
    "initializer_range": 0.02,
    "intermediate_size": 25600,
    "max_position_embeddings": 40960,
    "num_attention_heads": 64,
    "num_hidden_layers": 64,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-06,
    "rope_theta": 5000000,
    "use_cache": true,
    "vocab_size": 151936,
    "architectures": [
      "Qwen3ForCausalLM"
    ],
    "model_type": "qwen3",
    "rope_scaling": null,
    "torch_dtype": "bfloat16",
    "tie_word_embeddings": false
  },
  "audio_config": {
    "activation_dropout": 0,
    "activation_function": "gelu",
    "attention_dropout": 0,
    "conv_chunksize": 500,
    "d_model": 896,
    "downsample_hidden_size": 480,
    "dropout": 0,
    "encoder_attention_heads": 14,
    "encoder_ffn_dim": 3584,
    "encoder_layers": 18,
    "initializer_range": 0.02,
    "max_position_embeddings": 13,
    "model_type": "qwen3_asr_encoder_portable",
    "n_window": 50,
    "n_window_infer": 800,
    "num_key_value_heads": 14,
    "num_mel_bins": 128,
    "output_dim": 1024,
    "scale_embedding": false,
    "max_source_positions": 375
  }
}"#;

pub const AUDIO_PREPROCESSOR: &str = r#"{
  "chunk_length": 30,
  "dither": 0.0,
  "feature_extractor_type": "WhisperFeatureExtractor",
  "feature_size": 128,
  "hop_length": 160,
  "n_fft": 400,
  "n_samples": 480000,
  "nb_max_frames": 3000,
  "padding_side": "right",
  "padding_value": 0.0,
  "processor_class": "WhisperProcessor",
  "return_attention_mask": true,
  "sampling_rate": 16000
}
"#;

pub const ROOT_TAG: &str = r#"{"model_type": "sophon_realtime", "architectures": ["SophonRealtimeForConditionalGeneration"], "thinker_subdir": "thinker", "talker_subdir": "talker", "voices_subdir": "voices", "default_voice": "vivian_zh", "default_language": "zh", "talker_kind": "tag_tts"}
"#;

pub const ROOT_FLASH: &str = r#"{"model_type": "sophon_realtime", "architectures": ["SophonRealtimeForConditionalGeneration"], "thinker_subdir": "thinker", "talker_subdir": "talker", "voices_subdir": "voices", "default_voice": "chelsie", "default_language": "zh"}"#;

pub const ROOT_E2E: &str = r#"{"model_type": "sophon_realtime", "architectures": ["SophonRealtimeForConditionalGeneration"], "thinker_subdir": "thinker", "talker_subdir": "talker220", "voices_subdir": "voices", "default_voice": "chelsie", "default_language": "zh", "talker_kind": "e2e"}
"#;

pub const TALKER_TAG: &str = r#"{"model_type": "cosyvoice3", "architectures": ["CosyVoice3Model"]}
"#;

pub const BLANKEN_CONFIG: &str = r#"{
  "architectures": [
    "Qwen2ForCausalLM"
  ],
  "attention_dropout": 0.0,
  "bos_token_id": 151643,
  "eos_token_id": 151645,
  "hidden_act": "silu",
  "hidden_size": 896,
  "initializer_range": 0.02,
  "intermediate_size": 4864,
  "max_position_embeddings": 32768,
  "max_window_layers": 24,
  "model_type": "qwen2",
  "num_attention_heads": 14,
  "num_hidden_layers": 24,
  "num_key_value_heads": 2,
  "rms_norm_eps": 1e-06,
  "rope_theta": 1000000.0,
  "sliding_window": 32768,
  "tie_word_embeddings": true,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.40.1",
  "use_cache": true,
  "use_sliding_window": false,
  "vocab_size": 151936
}
"#;

pub const FLASH_TALKER: &str = r#"{
  "architectures": [
    "Qwen3TTSForConditionalGeneration"
  ],
  "assistant_token_id": 77091,
  "im_end_token_id": 151645,
  "im_start_token_id": 151644,
  "tts_bos_token_id": 151672,
  "tts_eos_token_id": 151673,
  "tts_pad_token_id": 151671,
  "model_type": "qwen3_tts",
  "tokenizer_type": "qwen3_tts_tokenizer_12hz",
  "tts_model_size": "1b7",
  "tts_model_type": "base",
  "speaker_encoder_config": {
    "enc_dim": 2048,
    "sample_rate": 24000
  },
  "talker_config": {
    "attention_bias": false,
    "attention_dropout": 0,
    "code_predictor_config": {
      "_name_or_path": "",
      "add_cross_attention": false,
      "architectures": null,
      "attention_bias": false,
      "attention_dropout": 0,
      "bad_words_ids": null,
      "begin_suppress_tokens": null,
      "bos_token_id": null,
      "chunk_size_feed_forward": 0,
      "cross_attention_hidden_size": null,
      "decoder_start_token_id": null,
      "diversity_penalty": 0.0,
      "do_sample": false,
      "early_stopping": false,
      "encoder_no_repeat_ngram_size": 0,
      "eos_token_id": null,
      "exponential_decay_length_penalty": null,
      "finetuning_task": null,
      "forced_bos_token_id": null,
      "forced_eos_token_id": null,
      "head_dim": 128,
      "hidden_act": "silu",
      "hidden_size": 1024,
      "id2label": {
        "0": "LABEL_0",
        "1": "LABEL_1"
      },
      "initializer_range": 0.02,
      "intermediate_size": 3072,
      "is_decoder": false,
      "is_encoder_decoder": false,
      "label2id": {
        "LABEL_0": 0,
        "LABEL_1": 1
      },
      "layer_types": [
        "full_attention",
        "full_attention",
        "full_attention",
        "full_attention",
        "full_attention"
      ],
      "length_penalty": 1.0,
      "max_length": 20,
      "max_position_embeddings": 65536,
      "max_window_layers": 28,
      "min_length": 0,
      "model_type": "qwen3_tts_talker_code_predictor",
      "no_repeat_ngram_size": 0,
      "num_attention_heads": 16,
      "num_beam_groups": 1,
      "num_beams": 1,
      "num_code_groups": 16,
      "num_hidden_layers": 5,
      "num_key_value_heads": 8,
      "num_return_sequences": 1,
      "output_attentions": false,
      "output_hidden_states": false,
      "output_scores": false,
      "pad_token_id": null,
      "prefix": null,
      "problem_type": null,
      "pruned_heads": {},
      "remove_invalid_values": false,
      "repetition_penalty": 1.0,
      "return_dict": true,
      "return_dict_in_generate": false,
      "rms_norm_eps": 1e-06,
      "rope_scaling": null,
      "rope_theta": 1000000,
      "sep_token_id": null,
      "sliding_window": null,
      "suppress_tokens": null,
      "task_specific_params": null,
      "temperature": 1.0,
      "tf_legacy_loss": false,
      "tie_encoder_decoder": false,
      "tie_word_embeddings": false,
      "tokenizer_class": null,
      "top_k": 50,
      "top_p": 1.0,
      "dtype": null,
      "torchscript": false,
      "typical_p": 1.0,
      "use_bfloat16": false,
      "use_cache": true,
      "use_sliding_window": false,
      "vocab_size": 2048
    },
    "codec_bos_id": 2149,
    "codec_eos_token_id": 2150,
    "codec_think_id": 2154,
    "codec_language_id": {
        "chinese": 2055,
        "english": 2050,
        "german": 2053,
        "italian": 2070,
        "portuguese": 2071,
        "spanish": 2054,
        "japanese": 2058,
        "korean": 2064,
        "french": 2061,
        "russian": 2069
    },
    "codec_nothink_id": 2155,
    "codec_pad_id": 2148,
    "codec_think_bos_id": 2156,
    "codec_think_eos_id": 2157,
    "spk_id": {
    },
    "spk_is_dialect": {
    },
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "initializer_range": 0.02,
    "intermediate_size": 6144,
    "max_position_embeddings": 32768,
    "model_type": "qwen3_tts_talker",
    "num_attention_heads": 16,
    "num_code_groups": 16,
    "num_hidden_layers": 28,
    "num_key_value_heads": 8,
    "position_id_per_seconds": 13,
    "rms_norm_eps": 1e-06,
    "rope_scaling": {
      "interleaved": true,
      "mrope_section": [
        24,
        20,
        20
      ],
      "rope_type": "default",
      "type": "default"
    },
    "rope_theta": 1000000,
    "sliding_window": null,
    "text_hidden_size": 2048,
    "text_vocab_size": 151936,
    "use_cache": true,
    "use_sliding_window": false,
    "vocab_size": 3072
  },
  "transformers_version": "4.57.3"
}
"#;

pub const FLASH_TALKER_PREPROCESSOR: &str = r#"{
  "padding_side": "left",
  "padding_value": 0.0,
  "processor_class": "Qwen3TTSProcessor",
  "return_attention_mask": true
}"#;

pub const FLASH_TOKENIZER: &str = r#"{
  "architectures": [
    "Qwen3TTSTokenizerV2Model"
  ],
  "model_type": "qwen3_tts_tokenizer_12hz",
  "encoder_valid_num_quantizers": 16,
  "input_sample_rate": 24000,
  "output_sample_rate": 24000,
  "decode_upsample_rate": 1920,
  "encode_downsample_rate": 1920,
  "decoder_config": {
    "attention_bias": false,
    "attention_dropout": 0.0,
    "latent_dim": 1024,
    "codebook_dim": 512,
    "codebook_size": 2048,
    "decoder_dim": 1536,
    "hidden_act": "silu",
    "hidden_size": 512,
    "intermediate_size": 1024,
    "layer_scale_initial_scale": 0.01,
    "max_position_embeddings": 8000,
    "head_dim": 64,
    "num_attention_heads": 16,
    "num_hidden_layers": 8,
    "num_key_value_heads": 16,
    "num_quantizers": 16,
    "num_semantic_quantizers": 1,
    "rms_norm_eps": 1e-05,
    "rope_theta": 10000,
    "semantic_codebook_size": 4096,
    "sliding_window": 72,
    "upsample_rates": [
      8,
      5,
      4,
      3
    ],
    "upsampling_ratios": [
      2,
      2
    ],
    "vector_quantization_hidden_dimension": 512
  },
  "encoder_config": {
    "_frame_rate": 12.5,
    "attention_bias": false,
    "attention_dropout": 0.0,
    "audio_channels": 1,
    "codebook_dim": 256,
    "codebook_size": 2048,
    "compress": 2,
    "dilation_growth_rate": 2,
    "dtype": "float32",
    "head_dim": 64,
    "hidden_act": "gelu",
    "hidden_size": 512,
    "initializer_range": 0.02,
    "intermediate_size": 2048,
    "kernel_size": 7,
    "last_kernel_size": 3,
    "layer_scale_initial_scale": 0.01,
    "max_position_embeddings": 8000,
    "norm_eps": 1e-05,
    "normalize": false,
    "num_attention_heads": 8,
    "num_filters": 64,
    "num_hidden_layers": 8,
    "num_key_value_heads": 8,
    "num_quantizers": 32,
    "num_residual_layers": 1,
    "num_semantic_quantizers": 1,
    "pad_mode": "constant",
    "residual_kernel_size": 3,
    "rope_theta": 10000.0,
    "sampling_rate": 24000,
    "sliding_window": 250,
    "transformers_version": "4.57.0.dev0",
    "trim_right_ratio": 1.0,
    "upsample_groups": 512,
    "upsampling_ratios": [
      8,
      6,
      5,
      4
    ],
    "use_cache": false,
    "use_causal_conv": true,
    "use_conv_shortcut": false,
    "use_streaming": false,
    "vector_quantization_hidden_dimension": 256
  },
  "transformers_version": "4.57.3"
}
"#;

pub const FLASH_TOKENIZER_PREPROCESSOR: &str = r#"{
  "chunk_length_s": null,
  "feature_extractor_type": "EncodecFeatureExtractor",
  "feature_size": 1,
  "overlap": null,
  "padding_side": "right",
  "padding_value": 0.0,
  "return_attention_mask": true,
  "sampling_rate": 24000
}
"#;

pub const E2E_TALKER220: &str = r#"{"model_type": "sophon_e2e_tts", "architectures": ["SophonE2ETalker"], "vocab_size": 151936, "hidden_size": 16}
"#;

pub const E2E_CONFIG: &str = r#"{
  "version": "e2-d3",
  "din": 5120,
  "d": 1280,
  "la": 2,
  "La": 20,
  "Lf": 2,
  "uwin": 120,
  "la_all": false,
  "la_layers": 1,
  "res_cap": 4.0,
  "soft_g": 0.0,
  "ch": 16,
  "left": 12,
  "psec": 3.0,
  "steps": 4,
  "cfg": 0.0,
  "prompt": "e3"
}"#;

pub const E2E_BASE: &str = r#"{
  "architectures": [
    "DuplexJevForConditionalGeneration"
  ],
  "audio_token_index": 151669,
  "hidden_size": 4096,
  "ignore_index": -100,
  "initializer_range": 0.02,
  "model_type": "ultravox",
  "norm_init": 0.4,
  "pad_token_id": 151645,
  "projector_act": "swiglu",
  "projector_ln_mid": true,
  "stack_factor": 2,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.51.3",
  "vocab_size": 151936,
  "text_config": {
    "attention_bias": false,
    "attention_dropout": 0.0,
    "bos_token_id": 151643,
    "dtype": "bfloat16",
    "eos_token_id": 151645,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 5120,
    "initializer_range": 0.02,
    "intermediate_size": 25600,
    "max_position_embeddings": 40960,
    "num_attention_heads": 64,
    "num_hidden_layers": 64,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-06,
    "rope_theta": 5000000,
    "use_cache": true,
    "vocab_size": 151936,
    "architectures": [
      "Qwen3ForCausalLM"
    ],
    "model_type": "qwen3",
    "rope_scaling": null,
    "torch_dtype": "bfloat16",
    "tie_word_embeddings": false
  },
  "audio_config": {
    "activation_dropout": 0,
    "activation_function": "gelu",
    "attention_dropout": 0,
    "conv_chunksize": 500,
    "d_model": 896,
    "downsample_hidden_size": 480,
    "dropout": 0,
    "encoder_attention_heads": 14,
    "encoder_ffn_dim": 3584,
    "encoder_layers": 18,
    "initializer_range": 0.02,
    "max_position_embeddings": 13,
    "model_type": "qwen3_asr_encoder_portable",
    "n_window": 50,
    "n_window_infer": 800,
    "num_key_value_heads": 14,
    "num_mel_bins": 128,
    "output_dim": 1024,
    "scale_embedding": false,
    "max_source_positions": 375
  },
  "audio_full_length": true
}
"#;

pub const E2E_ADAPTER: &str = r#"{
  "alora_invocation_tokens": null,
  "alpha_pattern": {},
  "arrow_config": null,
  "auto_mapping": {
    "base_model_class": "Qwen3ForCausalLM",
    "parent_library": "transformers.models.qwen3.modeling_qwen3"
  },
  "base_model_name_or_path": "DuplexJev-32B-Para-v15",
  "bias": "none",
  "corda_config": null,
  "ensure_weight_tying": false,
  "eva_config": null,
  "exclude_modules": null,
  "fan_in_fan_out": false,
  "inference_mode": true,
  "init_lora_weights": true,
  "kasa_config": null,
  "layer_replication": null,
  "layers_pattern": null,
  "layers_to_transform": null,
  "loftq_config": {},
  "lora_alpha": 32,
  "lora_bias": false,
  "lora_dropout": 0.05,
  "lora_ga_config": null,
  "megatron_config": null,
  "megatron_core": "megatron.core",
  "modules_to_save": null,
  "monteclora_config": null,
  "peft_type": "LORA",
  "peft_version": "0.21.0",
  "qalora_group_size": 16,
  "r": 16,
  "rank_pattern": {},
  "revision": null,
  "target_modules": [
    "v_proj",
    "q_proj",
    "up_proj",
    "gate_proj",
    "k_proj",
    "down_proj",
    "o_proj"
  ],
  "target_parameters": null,
  "task_type": null,
  "trainable_token_indices": null,
  "use_bdlora": null,
  "use_dora": false,
  "use_qalora": false,
  "use_rslora": false,
  "velora_config": null
}"#;
