use super::contract::{
    self, AUDIO_PAYLOAD, BASE_PAYLOAD, BLANKEN_PAYLOAD, CHELSIE_PAYLOAD, E2_PAYLOAD, EMBED_PAYLOAD,
    FLASH_TALKER_PAYLOAD, HIFT_PAYLOAD, LORA_PAYLOAD, TAG_FLOW_PHRASE, TALKER220_PAYLOAD,
    THINKER_BF16_BYTES, THINKER_F8_BYTES, THINKER_SHARD_PAYLOAD, TOKENIZER_PAYLOAD, VISUAL_PAYLOAD,
};
use super::header::HeaderDtype;
use super::published_config::{
    AUDIO_CONFIG, E2E_BASE, E2E_CONFIG, E2E_TALKER220, FLASH_TALKER, ROOT_FLASH, THINKER_CONFIG,
};

use serde_json::{Value, json};
use std::io::{Seek, SeekFrom, Write};
use std::path::PathBuf;

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new() -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("sophon-m0-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn assert_err(result: anyhow::Result<()>, needle: &str) {
    let message = format!("{:#}", result.expect_err("expected an error"));
    assert!(message.contains(needle), "{message}");
}

fn parse(text: &str) -> Value {
    serde_json::from_str(text).expect("embedded json")
}

fn dtype_bytes(census: &super::Census, dtype: HeaderDtype) -> u64 {
    census
        .values()
        .filter(|tensor| tensor.dtype == dtype)
        .map(|tensor| tensor.nbytes().unwrap())
        .sum()
}

#[test]
fn embedded_configs_reject_inserted_keys_and_number_forms() {
    for (label, text) in [
        ("thinker", THINKER_CONFIG),
        ("audio", AUDIO_CONFIG),
        ("flash-root", ROOT_FLASH),
        ("flash-talker", FLASH_TALKER),
        ("e2", E2E_CONFIG),
        ("talker220", E2E_TALKER220),
        ("base", E2E_BASE),
    ] {
        contract::expect_json(label, &parse(text), text).unwrap();
    }
    let mut thinker = parse(THINKER_CONFIG);
    thinker["text_config"]["rope_scaling"] = Value::Null;
    assert_err(
        contract::expect_json("thinker", &thinker, THINKER_CONFIG),
        "rope_scaling",
    );
    let mut thinker = parse(THINKER_CONFIG);
    thinker["quantization_config"]["version"] = json!("0");
    assert_err(
        contract::expect_json("thinker", &thinker, THINKER_CONFIG),
        "version",
    );
    let mut flash = parse(ROOT_FLASH);
    flash["talker_kind"] = json!("tag_tts");
    assert_err(
        contract::expect_json("flash-root", &flash, ROOT_FLASH),
        "talker_kind",
    );
    let mut audio = parse(AUDIO_CONFIG);
    audio["audio_full_length"] = json!(true);
    assert_err(
        contract::expect_json("audio", &audio, AUDIO_CONFIG),
        "audio_full_length",
    );
    assert!(parse(AUDIO_CONFIG).get("audio_full_length").is_none());
    assert_eq!(parse(E2E_BASE)["audio_full_length"], json!(true));
    let mut e2 = parse(E2E_CONFIG);
    e2["cfg"] = json!(0);
    assert_err(contract::expect_json("e2", &e2, E2E_CONFIG), "cfg");
}

#[test]
fn census_counts_shapes_and_byte_totals() {
    let thinker = super::census::thinker_shard_union().unwrap();
    assert_eq!(thinker.len(), 1456);
    assert_eq!(dtype_bytes(&thinker, HeaderDtype::F8E4M3), THINKER_F8_BYTES);
    assert_eq!(dtype_bytes(&thinker, HeaderDtype::Bf16), THINKER_BF16_BYTES);
    assert_eq!(THINKER_F8_BYTES + THINKER_BF16_BYTES, THINKER_SHARD_PAYLOAD);
    let q = "language_model.model.layers.0.self_attn.q_proj.weight";
    assert_eq!(thinker[q].dtype, HeaderDtype::F8E4M3);
    assert_eq!(thinker[q].shape, [8192, 5120]);
    assert_eq!(thinker[&format!("{q}_scale")].dtype, HeaderDtype::Bf16);
    assert_eq!(thinker[&format!("{q}_scale")].shape, [8192, 1]);
    contract::check_thinker_shard_union(&thinker).unwrap();

    let visual = super::census::visual_census().unwrap();
    assert_eq!(visual.len(), 351);
    assert_eq!(dtype_bytes(&visual, HeaderDtype::Bf16), VISUAL_PAYLOAD);
    assert_eq!(
        visual["model.visual.patch_embed.proj.weight"].shape,
        [1152, 3, 2, 16, 16]
    );

    let audio = super::census::audio_file_census().unwrap();
    assert_eq!(audio.len(), 301);
    assert_eq!(dtype_bytes(&audio, HeaderDtype::Bf16), AUDIO_PAYLOAD);

    let base = super::census::base_bf16_census().unwrap();
    assert_eq!(base.len(), 1008);
    assert_eq!(dtype_bytes(&base, HeaderDtype::Bf16), BASE_PAYLOAD);
    contract::check_bf16_base_against_thinker(&base).unwrap();

    let blanken = super::census::blanken_census().unwrap();
    assert_eq!(blanken.len(), 290);
    assert_eq!(dtype_bytes(&blanken, HeaderDtype::Bf16), BLANKEN_PAYLOAD);
    assert_eq!(blanken["model.layers.0.self_attn.q_proj.bias"].shape, [896]);
    contract::check_blanken(&blanken).unwrap();

    let flash = super::census::flash_talker_census().unwrap();
    assert_eq!(flash.len(), 480);
    assert!(
        flash
            .values()
            .all(|tensor| tensor.dtype == HeaderDtype::Bf16)
    );
    assert_eq!(dtype_bytes(&flash, HeaderDtype::Bf16), FLASH_TALKER_PAYLOAD);
    let predictor = parse(FLASH_TALKER);
    contract::assert_code_predictor_flags(&predictor).unwrap();

    let tokenizer = super::census::flash_tokenizer_census().unwrap();
    assert_eq!(tokenizer.len(), 496);
    assert_eq!(dtype_bytes(&tokenizer, HeaderDtype::F32), TOKENIZER_PAYLOAD);
    contract::check_tokenizer(&tokenizer).unwrap();

    let talker = super::census::talker220_census().unwrap();
    assert_eq!(talker.len(), 367);
    assert_eq!(talker["tin.0.weight"].shape, [1024, 2560]);
    assert_eq!(dtype_bytes(&talker, HeaderDtype::F32), TALKER220_PAYLOAD);

    let embed = super::census::e2e_embed_census().unwrap();
    assert_eq!(embed.len(), 1);
    assert_eq!(dtype_bytes(&embed, HeaderDtype::Bf16), EMBED_PAYLOAD);
    contract::check_e2e_width(&parse(E2E_TALKER220), &embed).unwrap();

    let e2 = super::census::e2_model_census().unwrap();
    assert_eq!(e2.len(), 609);
    assert_eq!(dtype_bytes(&e2, HeaderDtype::F32), E2_PAYLOAD);
    contract::check_e2_blocks(&parse(E2E_CONFIG), &e2).unwrap();

    let hift = super::census::e2_hift_census().unwrap();
    assert_eq!(hift.len(), 328);
    assert_eq!(
        hift["conv_pre.parametrizations.weight.original1"].shape,
        [512, 80, 5]
    );
    assert_eq!(dtype_bytes(&hift, HeaderDtype::F32), HIFT_PAYLOAD);

    let lora = super::census::lora_census().unwrap();
    assert_eq!(lora.len(), 896);
    let a = "base_model.model.language_model.model.layers.0.self_attn.q_proj.lora_A.weight";
    assert_eq!(lora[a].dtype, HeaderDtype::F32);
    assert_eq!(lora[a].shape, [16, 5120]);
    assert_eq!(dtype_bytes(&lora, HeaderDtype::F32), LORA_PAYLOAD);
    contract::check_lora_on_bf16_base(&lora, &base).unwrap();

    let voice = super::census::chelsie_census().unwrap();
    assert_eq!(voice.len(), 12);
    assert_eq!(voice["prompt_mel.en"].shape, [1, 80, 216]);
    assert_eq!(dtype_bytes(&voice, HeaderDtype::F32), CHELSIE_PAYLOAD);
}

#[test]
fn thinker_rejects_bf16_linear_missing_scale_visual_and_norm_dtype() {
    let q = "language_model.model.layers.0.self_attn.q_proj.weight";
    let mut bf16 = super::census::thinker_shard_union().unwrap();
    bf16.get_mut(q).unwrap().dtype = HeaderDtype::Bf16;
    assert_err(contract::check_thinker_shard_union(&bf16), q);

    let mut missing = super::census::thinker_shard_union().unwrap();
    missing.remove(&format!("{q}_scale"));
    assert_err(contract::check_thinker_shard_union(&missing), "_scale");

    let mut visual = super::census::thinker_shard_union().unwrap();
    visual.insert(
        "model.visual.pos_embed.weight".to_string(),
        super::TensorHeader::new(HeaderDtype::Bf16, &[2304, 1152]).unwrap(),
    );
    assert_err(contract::check_thinker_shard_union(&visual), "model.visual");

    let mut norm = super::census::thinker_shard_union().unwrap();
    norm.get_mut("language_model.model.layers.0.self_attn.q_norm.weight")
        .unwrap()
        .dtype = HeaderDtype::F8E4M3;
    assert_err(contract::check_thinker_shard_union(&norm), "q_norm");
}

#[test]
fn lora_rejects_fp8_thinker_as_base_and_blanken_rejects_lm_head() {
    let lora = super::census::lora_census().unwrap();
    let thinker = super::census::thinker_shard_union().unwrap();
    assert_err(
        contract::check_lora_on_bf16_base(&lora, &thinker),
        "base dtype",
    );

    let mut blanken = super::census::blanken_census().unwrap();
    blanken.insert(
        "lm_head.weight".to_string(),
        super::TensorHeader::new(HeaderDtype::Bf16, &[151936, 896]).unwrap(),
    );
    assert_err(contract::check_blanken(&blanken), "lm_head");
}

#[test]
fn tokenizer_rejects_a_deleted_encoder_tensor() {
    let mut tokenizer = super::census::flash_tokenizer_census().unwrap();
    let name = tokenizer
        .keys()
        .find(|name| name.starts_with("encoder."))
        .unwrap()
        .clone();
    tokenizer.remove(&name);
    assert_err(contract::check_tokenizer(&tokenizer), "encoder");
}

#[test]
fn e2e_width_stays_distinct_from_hidden_size() {
    let config = parse(E2E_TALKER220);
    let mut embed = super::census::e2e_embed_census().unwrap();
    embed.get_mut("emb").unwrap().shape = vec![151936, 16];
    assert_err(contract::check_e2e_width(&config, &embed), "emb shape");
    let mut widened = config.clone();
    widened["hidden_size"] = json!(2560);
    let embed = super::census::e2e_embed_census().unwrap();
    assert_err(contract::check_e2e_width(&widened, &embed), "hidden_size");
}

#[test]
fn tag_cfg_and_e2e_step_conflicts_both_stand() {
    let yaml = "training_cfg_rate: 0.2\ninference_cfg_rate: 0.7\n";
    contract::check_tag_cfg_conflict(yaml, TAG_FLOW_PHRASE).unwrap();
    assert_err(
        contract::check_tag_cfg_conflict("inference_cfg_rate: 0.0\n", TAG_FLOW_PHRASE),
        "0.0",
    );
    assert_err(
        contract::check_tag_cfg_conflict(
            "training_cfg_rate: 0.7\ninference_cfg_rate: 0.0\n",
            TAG_FLOW_PHRASE,
        ),
        "0.0",
    );
    assert_err(
        contract::check_tag_cfg_conflict(yaml, "4 steps"),
        "README flow line",
    );
    contract::check_e2e_step_conflict(4, "a 2-step decoder").unwrap();
    assert_err(
        contract::check_e2e_step_conflict(2, "a 2-step decoder"),
        "steps",
    );
    assert_err(
        contract::check_e2e_step_conflict(4, "four steps"),
        "README step line",
    );
}

#[test]
fn flash_weights_stay_bf16_when_use_bfloat16_is_false() {
    let config = parse(FLASH_TALKER);
    contract::assert_code_predictor_flags(&config).unwrap();
    let mut weights = super::census::flash_talker_census().unwrap();
    weights.get_mut("talker.model.norm.weight").unwrap().dtype = HeaderDtype::F32;
    assert_err(
        contract::expect_census(
            "flash",
            &weights,
            &super::census::flash_talker_census().unwrap(),
        ),
        "talker.model.norm.weight",
    );
}

#[test]
fn listed_tree_totals_and_absent_licence_files() {
    fn sum(files: &[super::tree_files::ListedFile]) -> u64 {
        files.iter().map(|file| file.size).sum()
    }
    fn has(files: &[super::tree_files::ListedFile], rel: &str) -> bool {
        files.iter().any(|file| file.rel == rel)
    }
    assert_eq!(super::tree_files::TAG_FILES.len(), 68);
    assert_eq!(super::tree_files::TAG_DIRS.len(), 7);
    assert_eq!(sum(super::tree_files::TAG_FILES), 44614290558);
    assert_eq!(super::tree_files::FLASH_FILES.len(), 56);
    assert_eq!(super::tree_files::FLASH_DIRS.len(), 6);
    assert_eq!(sum(super::tree_files::FLASH_FILES), 40888825603);
    assert_eq!(super::tree_files::E2E_FILES.len(), 74);
    assert_eq!(super::tree_files::E2E_DIRS.len(), 9);
    assert_eq!(sum(super::tree_files::E2E_FILES), 108290246270);
    assert!(!has(super::tree_files::TAG_FILES, "LICENSE"));
    assert!(has(super::tree_files::TAG_FILES, "talker/LICENSE"));
    assert!(has(super::tree_files::FLASH_FILES, "LICENSE"));
    assert!(has(super::tree_files::FLASH_FILES, "NOTICE"));
    assert!(!has(super::tree_files::E2E_FILES, "LICENSE"));
    assert!(!has(super::tree_files::E2E_FILES, "NOTICE"));
}

fn write_header(dir: &TempDir, name: &str, header: &Value, payload: u64) -> PathBuf {
    let json = serde_json::to_vec(header).unwrap();
    let path = dir.path.join(name);
    let mut file = std::fs::File::create(&path).unwrap();
    let len = u64::try_from(json.len()).unwrap();
    file.write_all(&len.to_le_bytes()).unwrap();
    file.write_all(&json).unwrap();
    file.set_len(8 + len + payload).unwrap();
    path
}

fn tensor(dtype: &str, shape: &[u64], start: u64, end: u64) -> Value {
    json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]})
}

#[test]
fn header_reader_checks_dtype_span_and_file_length() {
    let dir = TempDir::new();
    let header = json!({
        "__metadata__": {"format": "pt"},
        "w": tensor("F32", &[1], 0, 4)
    });
    let path = write_header(&dir, "ok.safetensors", &header, 4);
    let read = super::read_safetensors_header(&path).unwrap();
    assert_eq!(read.tensors.len(), 1);
    assert!(!read.tensors.contains_key("__metadata__"));
    assert_eq!(read.tensors["w"].dtype, HeaderDtype::F32);
    assert_eq!(read.data_end, 4);
    let len = read.file_len;
    std::fs::File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(len - 1)
        .unwrap();
    assert_err(
        super::read_safetensors_header(&path).map(|_| ()),
        "file length",
    );
    std::fs::File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(len + 1)
        .unwrap();
    assert_err(
        super::read_safetensors_header(&path).map(|_| ()),
        "file length",
    );

    let unknown = json!({"w": tensor("F64", &[1], 0, 4)});
    let path = write_header(&dir, "dtype.safetensors", &unknown, 4);
    assert_err(
        super::read_safetensors_header(&path).map(|_| ()),
        "unknown dtype",
    );

    let overlap = json!({
        "a": tensor("F32", &[1], 0, 4),
        "b": tensor("F32", &[1], 0, 4)
    });
    let path = write_header(&dir, "overlap.safetensors", &overlap, 4);
    assert_err(
        super::read_safetensors_header(&path).map(|_| ()),
        "gap or overlap",
    );

    let gap = json!({
        "a": tensor("F32", &[1], 0, 4),
        "b": tensor("F32", &[1], 8, 12)
    });
    let path = write_header(&dir, "gap.safetensors", &gap, 12);
    assert_err(
        super::read_safetensors_header(&path).map(|_| ()),
        "gap or overlap",
    );

    let short = json!({"w": tensor("F32", &[1], 0, 2)});
    let path = write_header(&dir, "short.safetensors", &short, 2);
    assert_err(super::read_safetensors_header(&path).map(|_| ()), "span");

    let path = dir.path.join("cap.safetensors");
    std::fs::File::create(&path)
        .unwrap()
        .write_all(&(64 * 1024 * 1024u64 + 1).to_le_bytes())
        .unwrap();
    assert_err(
        super::read_safetensors_header(&path).map(|_| ()),
        "header length",
    );
}

fn parse_bytes(json: &str, payload: u64) -> anyhow::Result<()> {
    let header_len = u64::try_from(json.len()).unwrap();
    let dir = TempDir::new();
    let path = dir.path.join("header.safetensors");
    let mut file = std::fs::File::create(&path)?;
    file.write_all(&header_len.to_le_bytes())?;
    file.write_all(json.as_bytes())?;
    file.set_len(8 + header_len + payload)?;
    super::read_safetensors_header(&path).map(|_| ())
}

#[test]
fn duplicate_header_keys_are_rejected() {
    let duplicate_tensor = concat!(
        r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"#,
        r#""w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#
    );
    assert_err(parse_bytes(duplicate_tensor, 4), "duplicate tensor w");
    let duplicate_field = r#"{"w":{"dtype":"F32","dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    assert_err(parse_bytes(duplicate_field, 4), "w duplicate key dtype");
}

#[test]
fn copy_safetensors_reads_one_span() {
    let dir = TempDir::new();
    let header = json!({
        "a": tensor("F32", &[1], 0, 4),
        "b": tensor("BF16", &[2], 4, 8)
    });
    let path = write_header(&dir, "one.safetensors", &header, 8);
    let read = super::read_safetensors_header(&path).unwrap();
    let data_start = 8 + read.header_len;
    let mut file = std::fs::File::options().write(true).open(&path).unwrap();
    file.seek(SeekFrom::Start(data_start + 4)).unwrap();
    file.write_all(&[0x11, 0x22, 0x33, 0x44]).unwrap();
    let mapped = super::header::open_shard(&path).unwrap();
    let copied = mapped.copy("b").unwrap();
    assert_eq!(copied.dtype, HeaderDtype::Bf16);
    assert_eq!(copied.shape, vec![2]);
    assert_eq!(copied.bytes, vec![0x11, 0x22, 0x33, 0x44]);
    let other = mapped.copy("a").unwrap();
    assert_eq!(other.bytes, vec![0, 0, 0, 0]);
    assert!(mapped.copy("missing").is_err());
}

#[test]
fn flash_encoder_names_reject_only_the_225_encoder_keys() {
    let census = super::census::flash_tokenizer_census().unwrap();
    let encoders: Vec<_> = census
        .keys()
        .filter(|name| name.starts_with("encoder."))
        .cloned()
        .collect();
    assert_eq!(encoders.len(), 225);
    for name in &encoders {
        let err = super::reject_flash_encoder_names([name.as_str()]).unwrap_err();
        assert!(err.to_string().contains(name), "{name} {err}");
    }
    let decoder = census
        .keys()
        .find(|name| name.starts_with("decoder."))
        .unwrap();
    super::reject_flash_encoder_names([decoder.as_str()]).unwrap();
    super::reject_flash_encoder_names(std::iter::empty::<&str>()).unwrap();
    super::reject_flash_encoder_names(["encoder.not_a_real_key"]).unwrap();
}

#[test]
#[ignore = "requires FF_SOPHON_ROOT"]
fn sophon_flash_encoder_header_is_rejected() {
    let root = std::env::var_os("FF_SOPHON_ROOT").unwrap_or_else(|| panic!("FF_SOPHON_ROOT"));
    let path = std::path::Path::new(&root)
        .join("Sophon-Realtime-32B-Flash/talker/speech_tokenizer/model.safetensors");
    let header = super::read_safetensors_header(&path).unwrap();
    let err = super::reject_flash_encoder_names(header.tensors.keys()).unwrap_err();
    assert!(
        err.to_string().contains("flash encoder key encoder."),
        "{err}"
    );
}

#[test]
#[ignore = "requires FF_SOPHON_ROOT"]
fn sophon_published_headers_match_the_contract() {
    let root = std::env::var_os("FF_SOPHON_ROOT").unwrap_or_else(|| panic!("FF_SOPHON_ROOT"));
    super::check_published_tree(std::path::Path::new(&root)).unwrap();
}
