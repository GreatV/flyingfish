//! Published Sophon tree files and byte sizes.

pub(super) struct ListedFile {
    pub rel: &'static str,
    pub size: u64,
}

pub(super) const TAG_FILES: &[ListedFile] = &[
    ListedFile {
        rel: ".gitattributes",
        size: 2902,
    },
    ListedFile {
        rel: "README.md",
        size: 9490,
    },
    ListedFile {
        rel: "README_EN.md",
        size: 9251,
    },
    ListedFile {
        rel: "config.json",
        size: 260,
    },
    ListedFile {
        rel: "talker/CosyVoice-BlankEN/config.json",
        size: 659,
    },
    ListedFile {
        rel: "talker/CosyVoice-BlankEN/generation_config.json",
        size: 242,
    },
    ListedFile {
        rel: "talker/CosyVoice-BlankEN/merges.txt",
        size: 1402109,
    },
    ListedFile {
        rel: "talker/CosyVoice-BlankEN/model.safetensors",
        size: 988097824,
    },
    ListedFile {
        rel: "talker/CosyVoice-BlankEN/tokenizer_config.json",
        size: 1287,
    },
    ListedFile {
        rel: "talker/CosyVoice-BlankEN/vocab.json",
        size: 2776833,
    },
    ListedFile {
        rel: "talker/LICENSE",
        size: 11357,
    },
    ListedFile {
        rel: "talker/NOTICE",
        size: 372,
    },
    ListedFile {
        rel: "talker/asset/dingding.png",
        size: 122824,
    },
    ListedFile {
        rel: "talker/campplus.onnx",
        size: 28303423,
    },
    ListedFile {
        rel: "talker/config.json",
        size: 67,
    },
    ListedFile {
        rel: "talker/configuration.json",
        size: 47,
    },
    ListedFile {
        rel: "talker/cosyvoice3.yaml",
        size: 6934,
    },
    ListedFile {
        rel: "talker/flow.decoder.estimator.fp32.onnx",
        size: 1326227682,
    },
    ListedFile {
        rel: "talker/flow.pt",
        size: 1329140683,
    },
    ListedFile {
        rel: "talker/hift.pt",
        size: 83202622,
    },
    ListedFile {
        rel: "talker/llm.pt",
        size: 2569227765,
    },
    ListedFile {
        rel: "talker/speech_tokenizer_v3.batch.onnx",
        size: 969451579,
    },
    ListedFile {
        rel: "talker/speech_tokenizer_v3.onnx",
        size: 969451503,
    },
    ListedFile {
        rel: "thinker/added_tokens.json",
        size: 730,
    },
    ListedFile {
        rel: "thinker/audio/config.json",
        size: 1728,
    },
    ListedFile {
        rel: "thinker/audio/model.safetensors",
        size: 405001088,
    },
    ListedFile {
        rel: "thinker/audio/preprocessor_config.json",
        size: 356,
    },
    ListedFile {
        rel: "thinker/chat_template.jinja",
        size: 5292,
    },
    ListedFile {
        rel: "thinker/config.json",
        size: 2392,
    },
    ListedFile {
        rel: "thinker/generation_config.json",
        size: 242,
    },
    ListedFile {
        rel: "thinker/merges.txt",
        size: 1671853,
    },
    ListedFile {
        rel: "thinker/model-v15-00001-of-00016.safetensors",
        size: 3879586648,
    },
    ListedFile {
        rel: "thinker/model-v15-00002-of-00016.safetensors",
        size: 2040187152,
    },
    ListedFile {
        rel: "thinker/model-v15-00003-of-00016.safetensors",
        size: 2082100536,
    },
    ListedFile {
        rel: "thinker/model-v15-00004-of-00016.safetensors",
        size: 2082141480,
    },
    ListedFile {
        rel: "thinker/model-v15-00005-of-00016.safetensors",
        size: 2129351336,
    },
    ListedFile {
        rel: "thinker/model-v15-00006-of-00016.safetensors",
        size: 2129315760,
    },
    ListedFile {
        rel: "thinker/model-v15-00007-of-00016.safetensors",
        size: 2082141480,
    },
    ListedFile {
        rel: "thinker/model-v15-00008-of-00016.safetensors",
        size: 2129351336,
    },
    ListedFile {
        rel: "thinker/model-v15-00009-of-00016.safetensors",
        size: 2129315744,
    },
    ListedFile {
        rel: "thinker/model-v15-00010-of-00016.safetensors",
        size: 2082141496,
    },
    ListedFile {
        rel: "thinker/model-v15-00011-of-00016.safetensors",
        size: 2129351336,
    },
    ListedFile {
        rel: "thinker/model-v15-00012-of-00016.safetensors",
        size: 2129315744,
    },
    ListedFile {
        rel: "thinker/model-v15-00013-of-00016.safetensors",
        size: 2082141496,
    },
    ListedFile {
        rel: "thinker/model-v15-00014-of-00016.safetensors",
        size: 2129351320,
    },
    ListedFile {
        rel: "thinker/model-v15-00015-of-00016.safetensors",
        size: 2129315752,
    },
    ListedFile {
        rel: "thinker/model-v15-00016-of-00016.safetensors",
        size: 1367840656,
    },
    ListedFile {
        rel: "thinker/model.safetensors.index.json",
        size: 166330,
    },
    ListedFile {
        rel: "thinker/preprocessor_config.json",
        size: 390,
    },
    ListedFile {
        rel: "thinker/processor_config.json",
        size: 1220,
    },
    ListedFile {
        rel: "thinker/special_tokens_map.json",
        size: 355,
    },
    ListedFile {
        rel: "thinker/tokenizer.json",
        size: 11422840,
    },
    ListedFile {
        rel: "thinker/tokenizer_config.json",
        size: 10929,
    },
    ListedFile {
        rel: "thinker/video_preprocessor_config.json",
        size: 385,
    },
    ListedFile {
        rel: "thinker/visual.safetensors",
        size: 1190572912,
    },
    ListedFile {
        rel: "thinker/vocab.json",
        size: 2776833,
    },
    ListedFile {
        rel: "voices/brand_en.pt",
        size: 138154,
    },
    ListedFile {
        rel: "voices/brand_en.wav",
        size: 271084,
    },
    ListedFile {
        rel: "voices/brand_zh.pt",
        size: 138154,
    },
    ListedFile {
        rel: "voices/brand_zh.wav",
        size: 279404,
    },
    ListedFile {
        rel: "voices/chelsie_en.pt",
        size: 76988,
    },
    ListedFile {
        rel: "voices/chelsie_en.wav",
        size: 147784,
    },
    ListedFile {
        rel: "voices/chelsie_zh.pt",
        size: 102716,
    },
    ListedFile {
        rel: "voices/chelsie_zh.wav",
        size: 198984,
    },
    ListedFile {
        rel: "voices/ryan_en.pt",
        size: 99425,
    },
    ListedFile {
        rel: "voices/ryan_en.wav",
        size: 303404,
    },
    ListedFile {
        rel: "voices/vivian_zh.pt",
        size: 125235,
    },
    ListedFile {
        rel: "voices/vivian_zh.wav",
        size: 376364,
    },
];
pub(super) const TAG_DIRS: &[&str] = &[
    ".",
    "talker",
    "talker/CosyVoice-BlankEN",
    "talker/asset",
    "thinker",
    "thinker/audio",
    "voices",
];
pub(super) const FLASH_FILES: &[ListedFile] = &[
    ListedFile {
        rel: ".gitattributes",
        size: 2443,
    },
    ListedFile {
        rel: "LICENSE",
        size: 11357,
    },
    ListedFile {
        rel: "NOTICE",
        size: 708,
    },
    ListedFile {
        rel: "README.md",
        size: 8216,
    },
    ListedFile {
        rel: "README_EN.md",
        size: 7910,
    },
    ListedFile {
        rel: "config.json",
        size: 231,
    },
    ListedFile {
        rel: "configuration.json",
        size: 48,
    },
    ListedFile {
        rel: "talker/config.json",
        size: 4494,
    },
    ListedFile {
        rel: "talker/configuration.json",
        size: 47,
    },
    ListedFile {
        rel: "talker/generation_config.json",
        size: 245,
    },
    ListedFile {
        rel: "talker/merges.txt",
        size: 1671839,
    },
    ListedFile {
        rel: "talker/model.safetensors",
        size: 3857413744,
    },
    ListedFile {
        rel: "talker/preprocessor_config.json",
        size: 127,
    },
    ListedFile {
        rel: "talker/speech_tokenizer/config.json",
        size: 2336,
    },
    ListedFile {
        rel: "talker/speech_tokenizer/configuration.json",
        size: 76,
    },
    ListedFile {
        rel: "talker/speech_tokenizer/model.safetensors",
        size: 682293092,
    },
    ListedFile {
        rel: "talker/speech_tokenizer/preprocessor_config.json",
        size: 234,
    },
    ListedFile {
        rel: "talker/tokenizer_config.json",
        size: 7344,
    },
    ListedFile {
        rel: "talker/vocab.json",
        size: 2776833,
    },
    ListedFile {
        rel: "thinker/added_tokens.json",
        size: 730,
    },
    ListedFile {
        rel: "thinker/audio/config.json",
        size: 1728,
    },
    ListedFile {
        rel: "thinker/audio/model.safetensors",
        size: 405001088,
    },
    ListedFile {
        rel: "thinker/audio/preprocessor_config.json",
        size: 356,
    },
    ListedFile {
        rel: "thinker/chat_template.jinja",
        size: 5292,
    },
    ListedFile {
        rel: "thinker/config.json",
        size: 2392,
    },
    ListedFile {
        rel: "thinker/generation_config.json",
        size: 242,
    },
    ListedFile {
        rel: "thinker/merges.txt",
        size: 1671853,
    },
    ListedFile {
        rel: "thinker/model-v15-00001-of-00016.safetensors",
        size: 3879586648,
    },
    ListedFile {
        rel: "thinker/model-v15-00002-of-00016.safetensors",
        size: 2040187152,
    },
    ListedFile {
        rel: "thinker/model-v15-00003-of-00016.safetensors",
        size: 2082100536,
    },
    ListedFile {
        rel: "thinker/model-v15-00004-of-00016.safetensors",
        size: 2082141480,
    },
    ListedFile {
        rel: "thinker/model-v15-00005-of-00016.safetensors",
        size: 2129351336,
    },
    ListedFile {
        rel: "thinker/model-v15-00006-of-00016.safetensors",
        size: 2129315760,
    },
    ListedFile {
        rel: "thinker/model-v15-00007-of-00016.safetensors",
        size: 2082141480,
    },
    ListedFile {
        rel: "thinker/model-v15-00008-of-00016.safetensors",
        size: 2129351336,
    },
    ListedFile {
        rel: "thinker/model-v15-00009-of-00016.safetensors",
        size: 2129315744,
    },
    ListedFile {
        rel: "thinker/model-v15-00010-of-00016.safetensors",
        size: 2082141496,
    },
    ListedFile {
        rel: "thinker/model-v15-00011-of-00016.safetensors",
        size: 2129351336,
    },
    ListedFile {
        rel: "thinker/model-v15-00012-of-00016.safetensors",
        size: 2129315744,
    },
    ListedFile {
        rel: "thinker/model-v15-00013-of-00016.safetensors",
        size: 2082141496,
    },
    ListedFile {
        rel: "thinker/model-v15-00014-of-00016.safetensors",
        size: 2129351320,
    },
    ListedFile {
        rel: "thinker/model-v15-00015-of-00016.safetensors",
        size: 2129315752,
    },
    ListedFile {
        rel: "thinker/model-v15-00016-of-00016.safetensors",
        size: 1367840656,
    },
    ListedFile {
        rel: "thinker/model.safetensors.index.json",
        size: 166330,
    },
    ListedFile {
        rel: "thinker/preprocessor_config.json",
        size: 390,
    },
    ListedFile {
        rel: "thinker/processor_config.json",
        size: 1220,
    },
    ListedFile {
        rel: "thinker/special_tokens_map.json",
        size: 355,
    },
    ListedFile {
        rel: "thinker/tokenizer.json",
        size: 11422840,
    },
    ListedFile {
        rel: "thinker/tokenizer_config.json",
        size: 10929,
    },
    ListedFile {
        rel: "thinker/video_preprocessor_config.json",
        size: 385,
    },
    ListedFile {
        rel: "thinker/visual.safetensors",
        size: 1190572912,
    },
    ListedFile {
        rel: "thinker/vocab.json",
        size: 2776833,
    },
    ListedFile {
        rel: "voices/brand_en.pt",
        size: 9776,
    },
    ListedFile {
        rel: "voices/brand_zh.pt",
        size: 9776,
    },
    ListedFile {
        rel: "voices/chelsie_en.pt",
        size: 9790,
    },
    ListedFile {
        rel: "voices/chelsie_zh.pt",
        size: 9790,
    },
];
pub(super) const FLASH_DIRS: &[&str] = &[
    ".",
    "talker",
    "talker/speech_tokenizer",
    "thinker",
    "thinker/audio",
    "voices",
];
pub(super) const E2E_FILES: &[ListedFile] = &[
    ListedFile {
        rel: ".gitattributes",
        size: 2635,
    },
    ListedFile {
        rel: "README.md",
        size: 18334,
    },
    ListedFile {
        rel: "adapters/tag/adapter_config.json",
        size: 1281,
    },
    ListedFile {
        rel: "adapters/tag/adapter_model.safetensors",
        size: 537005392,
    },
    ListedFile {
        rel: "base/added_tokens.json",
        size: 730,
    },
    ListedFile {
        rel: "base/config.json",
        size: 1758,
    },
    ListedFile {
        rel: "base/generation_config.json",
        size: 269,
    },
    ListedFile {
        rel: "base/merges.txt",
        size: 1671853,
    },
    ListedFile {
        rel: "base/model-v15-00001-of-00016.safetensors",
        size: 4277930296,
    },
    ListedFile {
        rel: "base/model-v15-00002-of-00016.safetensors",
        size: 4079061512,
    },
    ListedFile {
        rel: "base/model-v15-00003-of-00016.safetensors",
        size: 4162936592,
    },
    ListedFile {
        rel: "base/model-v15-00004-of-00016.safetensors",
        size: 4162936584,
    },
    ListedFile {
        rel: "base/model-v15-00005-of-00016.safetensors",
        size: 4257319840,
    },
    ListedFile {
        rel: "base/model-v15-00006-of-00016.safetensors",
        size: 4257319056,
    },
    ListedFile {
        rel: "base/model-v15-00007-of-00016.safetensors",
        size: 4162936584,
    },
    ListedFile {
        rel: "base/model-v15-00008-of-00016.safetensors",
        size: 4257319840,
    },
    ListedFile {
        rel: "base/model-v15-00009-of-00016.safetensors",
        size: 4257319048,
    },
    ListedFile {
        rel: "base/model-v15-00010-of-00016.safetensors",
        size: 4162936592,
    },
    ListedFile {
        rel: "base/model-v15-00011-of-00016.safetensors",
        size: 4257319840,
    },
    ListedFile {
        rel: "base/model-v15-00012-of-00016.safetensors",
        size: 4257319048,
    },
    ListedFile {
        rel: "base/model-v15-00013-of-00016.safetensors",
        size: 4162936592,
    },
    ListedFile {
        rel: "base/model-v15-00014-of-00016.safetensors",
        size: 4257319832,
    },
    ListedFile {
        rel: "base/model-v15-00015-of-00016.safetensors",
        size: 4257319056,
    },
    ListedFile {
        rel: "base/model-v15-00016-of-00016.safetensors",
        size: 2699109880,
    },
    ListedFile {
        rel: "base/model.safetensors.index.json",
        size: 98373,
    },
    ListedFile {
        rel: "base/normalizer.json",
        size: 52666,
    },
    ListedFile {
        rel: "base/preprocessor_config.json",
        size: 356,
    },
    ListedFile {
        rel: "base/special_tokens_map.json",
        size: 355,
    },
    ListedFile {
        rel: "base/tokenizer.json",
        size: 11422840,
    },
    ListedFile {
        rel: "base/tokenizer_config.json",
        size: 10929,
    },
    ListedFile {
        rel: "base/vocab.json",
        size: 2776833,
    },
    ListedFile {
        rel: "config.json",
        size: 257,
    },
    ListedFile {
        rel: "e2/config.json",
        size: 260,
    },
    ListedFile {
        rel: "e2/hift.safetensors",
        size: 83156276,
    },
    ListedFile {
        rel: "e2/model.safetensors",
        size: 3173884452,
    },
    ListedFile {
        rel: "talker220/config.json",
        size: 112,
    },
    ListedFile {
        rel: "talker220/embed.safetensors",
        size: 777912408,
    },
    ListedFile {
        rel: "talker220/model.safetensors",
        size: 1414679492,
    },
    ListedFile {
        rel: "talker220/tokenizer.json",
        size: 11422836,
    },
    ListedFile {
        rel: "talker220/tokenizer_config.json",
        size: 498,
    },
    ListedFile {
        rel: "thinker/added_tokens.json",
        size: 730,
    },
    ListedFile {
        rel: "thinker/audio/config.json",
        size: 1728,
    },
    ListedFile {
        rel: "thinker/audio/model.safetensors",
        size: 405001088,
    },
    ListedFile {
        rel: "thinker/audio/preprocessor_config.json",
        size: 356,
    },
    ListedFile {
        rel: "thinker/chat_template.jinja",
        size: 5292,
    },
    ListedFile {
        rel: "thinker/config.json",
        size: 2392,
    },
    ListedFile {
        rel: "thinker/generation_config.json",
        size: 242,
    },
    ListedFile {
        rel: "thinker/merges.txt",
        size: 1671853,
    },
    ListedFile {
        rel: "thinker/model-v15-00001-of-00016.safetensors",
        size: 3879586648,
    },
    ListedFile {
        rel: "thinker/model-v15-00002-of-00016.safetensors",
        size: 2040187152,
    },
    ListedFile {
        rel: "thinker/model-v15-00003-of-00016.safetensors",
        size: 2082100536,
    },
    ListedFile {
        rel: "thinker/model-v15-00004-of-00016.safetensors",
        size: 2082141480,
    },
    ListedFile {
        rel: "thinker/model-v15-00005-of-00016.safetensors",
        size: 2129351336,
    },
    ListedFile {
        rel: "thinker/model-v15-00006-of-00016.safetensors",
        size: 2129315760,
    },
    ListedFile {
        rel: "thinker/model-v15-00007-of-00016.safetensors",
        size: 2082141480,
    },
    ListedFile {
        rel: "thinker/model-v15-00008-of-00016.safetensors",
        size: 2129351336,
    },
    ListedFile {
        rel: "thinker/model-v15-00009-of-00016.safetensors",
        size: 2129315744,
    },
    ListedFile {
        rel: "thinker/model-v15-00010-of-00016.safetensors",
        size: 2082141496,
    },
    ListedFile {
        rel: "thinker/model-v15-00011-of-00016.safetensors",
        size: 2129351336,
    },
    ListedFile {
        rel: "thinker/model-v15-00012-of-00016.safetensors",
        size: 2129315744,
    },
    ListedFile {
        rel: "thinker/model-v15-00013-of-00016.safetensors",
        size: 2082141496,
    },
    ListedFile {
        rel: "thinker/model-v15-00014-of-00016.safetensors",
        size: 2129351320,
    },
    ListedFile {
        rel: "thinker/model-v15-00015-of-00016.safetensors",
        size: 2129315752,
    },
    ListedFile {
        rel: "thinker/model-v15-00016-of-00016.safetensors",
        size: 1367840656,
    },
    ListedFile {
        rel: "thinker/model.safetensors.index.json",
        size: 166330,
    },
    ListedFile {
        rel: "thinker/preprocessor_config.json",
        size: 390,
    },
    ListedFile {
        rel: "thinker/processor_config.json",
        size: 1220,
    },
    ListedFile {
        rel: "thinker/special_tokens_map.json",
        size: 355,
    },
    ListedFile {
        rel: "thinker/tokenizer.json",
        size: 11422840,
    },
    ListedFile {
        rel: "thinker/tokenizer_config.json",
        size: 10929,
    },
    ListedFile {
        rel: "thinker/video_preprocessor_config.json",
        size: 385,
    },
    ListedFile {
        rel: "thinker/visual.safetensors",
        size: 1190572912,
    },
    ListedFile {
        rel: "thinker/vocab.json",
        size: 2776833,
    },
    ListedFile {
        rel: "voices/chelsie.safetensors",
        size: 2199736,
    },
];
pub(super) const E2E_DIRS: &[&str] = &[
    ".",
    "adapters",
    "adapters/tag",
    "base",
    "e2",
    "talker220",
    "thinker",
    "thinker/audio",
    "voices",
];
