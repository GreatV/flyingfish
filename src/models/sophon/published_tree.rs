use super::contract::{
    AUDIO_PAYLOAD, BASE_FILE_BYTES, BASE_PAYLOAD, BLANKEN_PAYLOAD, CHELSIE_PAYLOAD, E2_PAYLOAD,
    EMBED_PAYLOAD, FLASH_TALKER_PAYLOAD, HIFT_PAYLOAD, LORA_PAYLOAD, TALKER220_PAYLOAD,
    THINKER_BF16_BYTES, THINKER_F8_BYTES, THINKER_SHARD_PAYLOAD, THINKER_V15_FILE_BYTES,
    TOKENIZER_PAYLOAD, VISUAL_PAYLOAD, assert_code_predictor_flags, census_bytes,
    check_bf16_base_against_thinker, check_blanken, check_e2_blocks, check_e2e_step_conflict,
    check_e2e_width, check_lora_on_bf16_base, check_tag_cfg_conflict, check_thinker_shard_union,
    check_tokenizer, expect_census, expect_config_file, require_substr, take_prefix,
};
use super::{
    Census, HeaderDtype, SafetensorsHeader, census, published_config, read_audio_spec,
    read_safetensors_header, read_thinker, tree_files,
};
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, PartialEq, Eq)]
struct FileId {
    dev: u64,
    ino: u64,
}

struct Node {
    size: u64,
    mode: u32,
    id: FileId,
}

struct Loaded {
    name: &'static str,
    dir: PathBuf,
    files: BTreeMap<String, Node>,
    dirs: BTreeMap<String, Node>,
}

struct TreeSpec {
    name: &'static str,
    files: &'static [tree_files::ListedFile],
    dirs: &'static [&'static str],
    bytes: u64,
}

const TAG: TreeSpec = TreeSpec {
    name: "Sophon-Realtime-32B-Tag",
    files: tree_files::TAG_FILES,
    dirs: tree_files::TAG_DIRS,
    bytes: 44614290558,
};
const FLASH: TreeSpec = TreeSpec {
    name: "Sophon-Realtime-32B-Flash",
    files: tree_files::FLASH_FILES,
    dirs: tree_files::FLASH_DIRS,
    bytes: 40888825603,
};
const E2E: TreeSpec = TreeSpec {
    name: "Sophon-Realtime-32B-E2E",
    files: tree_files::E2E_FILES,
    dirs: tree_files::E2E_DIRS,
    bytes: 108290246270,
};

pub fn check_published_tree(root: &Path) -> Result<()> {
    check_published_unix(root)
}

#[cfg(unix)]
fn check_published_unix(root: &Path) -> Result<()> {
    let tag = load_tree(root, &TAG)?;
    let flash = load_tree(root, &FLASH)?;
    let e2e = load_tree(root, &E2E)?;
    check_shared_thinker(&tag, &flash, &e2e)?;
    for tree in [&tag, &flash, &e2e] {
        check_thinker_configs(tree)?;
    }
    check_thinker_headers(&tag)?;
    check_tag(&tag)?;
    check_flash(&flash)?;
    check_e2e(&e2e)?;
    Ok(())
}

#[cfg(not(unix))]
fn check_published_unix(root: &Path) -> Result<()> {
    let _ = root;
    bail!("sophon header identity requires unix file ids")
}

#[cfg(unix)]
fn node_from(meta: &std::fs::Metadata) -> Node {
    use std::os::unix::fs::MetadataExt;
    Node {
        size: meta.len(),
        mode: meta.mode() & 0o777,
        id: FileId {
            dev: meta.dev(),
            ino: meta.ino(),
        },
    }
}

#[cfg(unix)]
fn load_tree(root: &Path, spec: &TreeSpec) -> Result<Loaded> {
    let walked = walk_dir(&root.join(spec.name), spec.name)?;
    let mut expected = BTreeMap::new();
    for file in spec.files {
        ensure!(
            expected.insert(file.rel, file.size).is_none(),
            "duplicate {}",
            file.rel
        );
    }
    let found_names: BTreeSet<&str> = walked.files.keys().map(String::as_str).collect();
    let expected_names: BTreeSet<&str> = expected.keys().copied().collect();
    if found_names != expected_names {
        bail!("{}", set_diff(spec.name, &found_names, &expected_names));
    }
    let mut total = 0u64;
    for (rel, node) in &walked.files {
        let size = expected[rel.as_str()];
        ensure!(
            node.size == size,
            "{} size {} != {size}",
            label(spec.name, rel),
            node.size
        );
        ensure!(
            node.mode == 0o444,
            "{} mode {:o}",
            label(spec.name, rel),
            node.mode
        );
        total = total.checked_add(node.size).context("tree bytes")?;
    }
    ensure!(total == spec.bytes, "{} bytes {total}", spec.name);
    ensure!(
        walked.files.len() == spec.files.len(),
        "{} file count",
        spec.name
    );
    let found_dirs: BTreeSet<&str> = walked.dirs.keys().map(String::as_str).collect();
    let expected_dirs: BTreeSet<&str> = spec.dirs.iter().copied().collect();
    if found_dirs != expected_dirs {
        bail!("{}", set_diff(spec.name, &found_dirs, &expected_dirs));
    }
    for (rel, node) in &walked.dirs {
        ensure!(
            node.mode == 0o555,
            "{} dir mode {:o}",
            label(spec.name, rel),
            node.mode
        );
    }
    Ok(Loaded {
        name: spec.name,
        dir: root.join(spec.name),
        files: walked.files,
        dirs: walked.dirs,
    })
}

struct Walked {
    files: BTreeMap<String, Node>,
    dirs: BTreeMap<String, Node>,
}

#[cfg(unix)]
fn walk_dir(dir: &Path, tree: &str) -> Result<Walked> {
    let mut files = BTreeMap::new();
    let mut dirs = BTreeMap::new();
    walk_one(dir, tree, ".", &mut files, &mut dirs)?;
    Ok(Walked { files, dirs })
}

#[cfg(unix)]
fn walk_one(
    dir: &Path,
    tree: &str,
    rel: &str,
    files: &mut BTreeMap<String, Node>,
    dirs: &mut BTreeMap<String, Node>,
) -> Result<()> {
    let meta =
        std::fs::symlink_metadata(dir).with_context(|| format!("stat {}", label(tree, rel)))?;
    if meta.file_type().is_symlink() {
        bail!("symlink {}", label(tree, rel));
    }
    ensure!(meta.is_dir(), "{} is not a directory", label(tree, rel));
    dirs.insert(rel.to_string(), node_from(&meta));
    let entries = std::fs::read_dir(dir).with_context(|| format!("read {}", label(tree, rel)))?;
    for entry in entries {
        let entry = entry.with_context(|| format!("read {}", label(tree, rel)))?;
        let name = entry.file_name();
        let name = name
            .to_str()
            .with_context(|| format!("non-utf8 name in {}", label(tree, rel)))?;
        let child = if rel == "." {
            name.to_string()
        } else {
            format!("{rel}/{name}")
        };
        let meta = std::fs::symlink_metadata(entry.path())
            .with_context(|| format!("stat {}", label(tree, &child)))?;
        if meta.file_type().is_symlink() {
            bail!("symlink {}", label(tree, &child));
        } else if meta.is_dir() {
            walk_one(&entry.path(), tree, &child, files, dirs)?;
        } else if meta.is_file() {
            files.insert(child, node_from(&meta));
        } else {
            bail!("unexpected entry {}", label(tree, &child));
        }
    }
    Ok(())
}

fn label(tree: &str, rel: &str) -> String {
    if rel == "." {
        tree.to_string()
    } else {
        format!("{tree}/{rel}")
    }
}

fn set_diff(tree: &str, found: &BTreeSet<&str>, expected: &BTreeSet<&str>) -> String {
    let missing: Vec<&str> = expected.difference(found).take(8).copied().collect();
    let extra: Vec<&str> = found.difference(expected).take(8).copied().collect();
    format!("{tree} missing {missing:?} extra {extra:?}")
}

fn file_id(tree: &Loaded, rel: &str) -> Result<FileId> {
    Ok(tree
        .files
        .get(rel)
        .with_context(|| format!("{} missing {rel}", tree.name))?
        .id)
}

fn dir_id(tree: &Loaded, rel: &str) -> Result<FileId> {
    Ok(tree
        .dirs
        .get(rel)
        .with_context(|| format!("{} missing dir {rel}", tree.name))?
        .id)
}

fn check_shared_thinker(tag: &Loaded, flash: &Loaded, e2e: &Loaded) -> Result<()> {
    for rel in tag.files.keys() {
        if !rel.starts_with("thinker/") {
            continue;
        }
        let tag_id = file_id(tag, rel)?;
        ensure!(file_id(flash, rel)? == tag_id, "Flash {rel} file id");
        ensure!(file_id(e2e, rel)? == tag_id, "E2E {rel} file id");
    }
    for rel in ["thinker", "thinker/audio"] {
        let tag_id = dir_id(tag, rel)?;
        let flash_id = dir_id(flash, rel)?;
        let e2e_id = dir_id(e2e, rel)?;
        ensure!(
            tag_id != flash_id && tag_id != e2e_id && flash_id != e2e_id,
            "{rel} directory file id"
        );
    }
    ensure!(
        file_id(e2e, "base/model-v15-00001-of-00016.safetensors")?
            != file_id(e2e, "thinker/model-v15-00001-of-00016.safetensors")?,
        "base shard 1 file id"
    );
    Ok(())
}

fn text_at(tree: &Loaded, rel: &str) -> Result<String> {
    let name = label(tree.name, rel);
    std::fs::read_to_string(tree.dir.join(rel)).with_context(|| format!("read {name}"))
}

fn config_at(tree: &Loaded, rel: &str, embedded: &str) -> Result<Value> {
    expect_config_file(&label(tree.name, rel), &tree.dir.join(rel), embedded)
}

fn header_at(tree: &Loaded, rel: &str) -> Result<SafetensorsHeader> {
    read_safetensors_header(&tree.dir.join(rel))
        .with_context(|| format!("{} header", label(tree.name, rel)))
}

struct WeightIndex {
    tensors: BTreeMap<String, String>,
    metadata: Value,
}

fn read_weight_index(tree: &Loaded, rel: &str) -> Result<WeightIndex> {
    let name = label(tree.name, rel);
    let value: Value =
        serde_json::from_str(&text_at(tree, rel)?).with_context(|| format!("parse {name}"))?;
    let object = value
        .as_object()
        .with_context(|| format!("{name} object"))?;
    ensure!(
        object.len() == 2 && object.contains_key("metadata") && object.contains_key("weight_map"),
        "{name} index keys"
    );
    let metadata = object
        .get("metadata")
        .cloned()
        .with_context(|| format!("{name} metadata"))?;
    let map = object["weight_map"]
        .as_object()
        .with_context(|| format!("{name} weight_map"))?;
    let mut tensors = BTreeMap::new();
    for (tensor, file) in map {
        let file = file.as_str().with_context(|| format!("{name} {tensor}"))?;
        ensure!(
            tensors.insert(tensor.clone(), file.to_string()).is_none(),
            "duplicate {tensor}"
        );
    }
    Ok(WeightIndex { tensors, metadata })
}

fn headers_for_index(
    tree: &Loaded,
    dir_rel: &str,
    index: &WeightIndex,
) -> Result<BTreeMap<String, SafetensorsHeader>> {
    let mut names = BTreeSet::new();
    for file in index.tensors.values() {
        names.insert(file.clone());
    }
    let mut headers = BTreeMap::new();
    for file in names {
        let header = header_at(tree, &format!("{dir_rel}/{file}"))?;
        headers.insert(file, header);
    }
    Ok(headers)
}

fn index_agrees(
    label: &str,
    index: &WeightIndex,
    headers: &BTreeMap<String, SafetensorsHeader>,
) -> Result<()> {
    let mut seen = BTreeSet::new();
    for (file, header) in headers {
        for name in header.tensors.keys() {
            let pointed = index
                .tensors
                .get(name)
                .with_context(|| format!("{label} header tensor {name} missing from index"))?;
            ensure!(
                pointed == file,
                "{label} {name} index file {pointed} header file {file}"
            );
            ensure!(seen.insert(name.clone()), "{label} duplicate {name}");
        }
    }
    for name in index.tensors.keys() {
        ensure!(
            seen.contains(name),
            "{label} index tensor {name} missing from headers"
        );
    }
    Ok(())
}

fn union_headers(
    headers: &BTreeMap<String, SafetensorsHeader>,
    files: &[String],
) -> Result<Census> {
    let mut out = Census::new();
    for file in files {
        let header = headers
            .get(file)
            .with_context(|| format!("missing header {file}"))?;
        for (name, tensor) in &header.tensors {
            ensure!(
                out.insert(name.clone(), tensor.clone()).is_none(),
                "duplicate tensor {name}"
            );
        }
    }
    Ok(out)
}

fn sum_data_end(headers: &BTreeMap<String, SafetensorsHeader>, files: &[String]) -> Result<u64> {
    let mut total = 0u64;
    for file in files {
        let header = headers
            .get(file)
            .with_context(|| format!("missing header {file}"))?;
        total = total
            .checked_add(header.data_end)
            .context("payload bytes")?;
    }
    Ok(total)
}

fn sum_rel_sizes(tree: &Loaded, rels: &[String]) -> Result<u64> {
    let mut total = 0u64;
    for rel in rels {
        let node = tree
            .files
            .get(rel)
            .with_context(|| format!("missing {rel}"))?;
        total = total.checked_add(node.size).context("file bytes")?;
    }
    Ok(total)
}

fn v15_files() -> Vec<String> {
    (1..=16)
        .map(|index| format!("model-v15-{index:05}-of-00016.safetensors"))
        .collect()
}

fn file_set_eq(
    label: &str,
    headers: &BTreeMap<String, SafetensorsHeader>,
    files: &[String],
) -> Result<()> {
    let found: BTreeSet<&str> = headers.keys().map(String::as_str).collect();
    let want: BTreeSet<&str> = files.iter().map(String::as_str).collect();
    if found != want {
        bail!("{}", set_diff(label, &found, &want));
    }
    Ok(())
}

fn check_thinker_configs(tree: &Loaded) -> Result<()> {
    let thinker = config_at(
        tree,
        "thinker/config.json",
        published_config::THINKER_CONFIG,
    )?;
    read_thinker(&thinker)?;
    config_at(
        tree,
        "thinker/preprocessor_config.json",
        published_config::THINKER_PREPROCESSOR,
    )?;
    let audio = config_at(
        tree,
        "thinker/audio/config.json",
        published_config::AUDIO_CONFIG,
    )?;
    read_audio_spec(&audio)?;
    config_at(
        tree,
        "thinker/audio/preprocessor_config.json",
        published_config::AUDIO_PREPROCESSOR,
    )?;
    Ok(())
}

fn check_thinker_headers(tree: &Loaded) -> Result<()> {
    let index = read_weight_index(tree, "thinker/model.safetensors.index.json")?;
    ensure!(
        index
            .metadata
            .as_object()
            .is_some_and(|object| object.is_empty()),
        "thinker index metadata"
    );
    ensure!(
        index.tensors.len() == 1807,
        "thinker index {}",
        index.tensors.len()
    );
    let headers = headers_for_index(tree, "thinker", &index)?;
    let mut files = v15_files();
    files.push("visual.safetensors".to_string());
    file_set_eq("thinker index files", &headers, &files)?;
    index_agrees(&label(tree.name, "thinker"), &index, &headers)?;
    let v15 = v15_files();
    for file in &v15 {
        let header = headers
            .get(file)
            .with_context(|| format!("missing header {file}"))?;
        if let Some(name) = header
            .tensors
            .keys()
            .find(|name| name.starts_with("model.visual"))
        {
            bail!("{file} contains {name}");
        }
    }
    let union = union_headers(&headers, &v15)?;
    ensure!(union.len() == 1456, "v15 union {}", union.len());
    ensure!(
        census_bytes(&union, HeaderDtype::F8E4M3)? == THINKER_F8_BYTES,
        "f8 bytes"
    );
    ensure!(
        census_bytes(&union, HeaderDtype::Bf16)? == THINKER_BF16_BYTES,
        "shard bf16 bytes"
    );
    ensure!(
        sum_data_end(&headers, &v15)? == THINKER_SHARD_PAYLOAD,
        "thinker shard payload"
    );
    let rels: Vec<String> = v15.iter().map(|file| format!("thinker/{file}")).collect();
    ensure!(
        sum_rel_sizes(tree, &rels)? == THINKER_V15_FILE_BYTES,
        "thinker v15 file bytes"
    );
    check_thinker_shard_union(&union)?;
    let audio_names: Vec<&String> = union
        .keys()
        .filter(|name| name.starts_with("audio_tower."))
        .collect();
    ensure!(
        audio_names.len() == 297,
        "audio_tower tensors {}",
        audio_names.len()
    );
    let shard1 = &headers
        .get("model-v15-00001-of-00016.safetensors")
        .context("model-v15-00001-of-00016.safetensors")?
        .tensors;
    for name in &audio_names {
        ensure!(shard1.contains_key(*name), "shard 1 missing {name}");
    }
    let projector_names: Vec<&String> = union
        .keys()
        .filter(|name| name.starts_with("multi_modal_projector."))
        .collect();
    ensure!(
        projector_names.len() == 4,
        "projector tensors {}",
        projector_names.len()
    );
    let shard16 = &headers
        .get("model-v15-00016-of-00016.safetensors")
        .context("model-v15-00016-of-00016.safetensors")?
        .tensors;
    for name in &projector_names {
        ensure!(shard16.contains_key(*name), "shard 16 missing {name}");
    }
    let visual = headers
        .get("visual.safetensors")
        .context("visual.safetensors")?;
    ensure!(
        visual.data_end == VISUAL_PAYLOAD,
        "visual payload {}",
        visual.data_end
    );
    expect_census("visual", &visual.tensors, &census::visual_census()?)?;
    let audio = header_at(tree, "thinker/audio/model.safetensors")?;
    ensure!(
        audio.data_end == AUDIO_PAYLOAD,
        "audio payload {}",
        audio.data_end
    );
    expect_census("audio file", &audio.tensors, &census::audio_file_census()?)?;
    let mut subset = take_prefix(&union, "audio_tower.");
    subset.append(&mut take_prefix(&union, "multi_modal_projector."));
    expect_census("audio matches shards", &audio.tensors, &subset)
}

fn check_tag(tree: &Loaded) -> Result<()> {
    config_at(tree, "config.json", published_config::ROOT_TAG)?;
    config_at(tree, "talker/config.json", published_config::TALKER_TAG)?;
    config_at(
        tree,
        "talker/CosyVoice-BlankEN/config.json",
        published_config::BLANKEN_CONFIG,
    )?;
    let blanken = header_at(tree, "talker/CosyVoice-BlankEN/model.safetensors")?;
    ensure!(
        blanken.data_end == BLANKEN_PAYLOAD,
        "BlankEN payload {}",
        blanken.data_end
    );
    check_blanken(&blanken.tensors)?;
    check_tag_cfg_conflict(
        &text_at(tree, "talker/cosyvoice3.yaml")?,
        &text_at(tree, "README_EN.md")?,
    )?;
    let notice = text_at(tree, "talker/NOTICE")?;
    require_substr("Tag/talker/NOTICE", &notice, "tag-tts")?;
    require_substr(
        "Tag/talker/NOTICE",
        &notice,
        "Copyright 2026 Adventists.ai and the tag-tts authors.",
    )?;
    require_substr("Tag/talker/NOTICE", &notice, "Fun-CosyVoice3-0.5B-2512")?;
    require_substr("Tag/talker/NOTICE", &notice, "Only llm.pt was modified")?;
    let license = text_at(tree, "talker/LICENSE")?;
    require_substr("Tag/talker/LICENSE", &license, "Apache License")?;
    require_substr("Tag/talker/LICENSE", &license, "Version 2.0, January 2004")
}

fn check_flash(tree: &Loaded) -> Result<()> {
    config_at(tree, "config.json", published_config::ROOT_FLASH)?;
    let talker = config_at(tree, "talker/config.json", published_config::FLASH_TALKER)?;
    assert_code_predictor_flags(&talker)?;
    config_at(
        tree,
        "talker/preprocessor_config.json",
        published_config::FLASH_TALKER_PREPROCESSOR,
    )?;
    config_at(
        tree,
        "talker/speech_tokenizer/config.json",
        published_config::FLASH_TOKENIZER,
    )?;
    config_at(
        tree,
        "talker/speech_tokenizer/preprocessor_config.json",
        published_config::FLASH_TOKENIZER_PREPROCESSOR,
    )?;
    let weights = header_at(tree, "talker/model.safetensors")?;
    ensure!(
        weights.data_end == FLASH_TALKER_PAYLOAD,
        "flash talker payload {}",
        weights.data_end
    );
    ensure!(
        weights
            .tensors
            .values()
            .all(|tensor| tensor.dtype == HeaderDtype::Bf16),
        "flash talker dtype"
    );
    expect_census(
        "flash talker",
        &weights.tensors,
        &census::flash_talker_census()?,
    )?;
    let tokenizer = header_at(tree, "talker/speech_tokenizer/model.safetensors")?;
    ensure!(
        tokenizer.data_end == TOKENIZER_PAYLOAD,
        "tokenizer payload {}",
        tokenizer.data_end
    );
    check_tokenizer(&tokenizer.tensors)?;
    let license = text_at(tree, "LICENSE")?;
    require_substr("Flash/LICENSE", &license, "Apache License")?;
    require_substr("Flash/LICENSE", &license, "Version 2.0, January 2004")?;
    let notice = text_at(tree, "NOTICE")?;
    require_substr("Flash/NOTICE", &notice, "Copyright 2026 Adventists.ai.")?;
    require_substr("Flash/NOTICE", &notice, "Apache License 2.0")
}

fn check_base(tree: &Loaded) -> Result<Census> {
    let index = read_weight_index(tree, "base/model.safetensors.index.json")?;
    let metadata = index.metadata.as_object().context("base metadata")?;
    ensure!(metadata.len() == 1, "base metadata keys");
    ensure!(
        metadata.get("total_size").and_then(Value::as_u64) == Some(BASE_PAYLOAD),
        "base total_size"
    );
    ensure!(
        index.tensors.len() == 1008,
        "base index {}",
        index.tensors.len()
    );
    ensure!(
        !index
            .tensors
            .keys()
            .any(|name| name.starts_with("model.visual")),
        "base index visual"
    );
    ensure!(
        !index
            .tensors
            .keys()
            .any(|name| name.ends_with(".weight_scale")),
        "base index scale"
    );
    ensure!(
        !index
            .tensors
            .values()
            .any(|file| file == "visual.safetensors"),
        "base visual file"
    );
    let headers = headers_for_index(tree, "base", &index)?;
    let files = v15_files();
    file_set_eq("base index files", &headers, &files)?;
    index_agrees("E2E/base", &index, &headers)?;
    let union = union_headers(&headers, &files)?;
    ensure!(
        sum_data_end(&headers, &files)? == BASE_PAYLOAD,
        "base payload"
    );
    let rels: Vec<String> = files.iter().map(|file| format!("base/{file}")).collect();
    ensure!(
        sum_rel_sizes(tree, &rels)? == BASE_FILE_BYTES,
        "base file bytes"
    );
    check_bf16_base_against_thinker(&union)?;
    Ok(union)
}

fn check_e2e(tree: &Loaded) -> Result<()> {
    config_at(tree, "config.json", published_config::ROOT_E2E)?;
    let talker_cfg = config_at(
        tree,
        "talker220/config.json",
        published_config::E2E_TALKER220,
    )?;
    let embed = header_at(tree, "talker220/embed.safetensors")?;
    ensure!(
        embed.data_end == EMBED_PAYLOAD,
        "embed payload {}",
        embed.data_end
    );
    check_e2e_width(&talker_cfg, &embed.tensors)?;
    expect_census("embed", &embed.tensors, &census::e2e_embed_census()?)?;
    let talker = header_at(tree, "talker220/model.safetensors")?;
    ensure!(
        talker.data_end == TALKER220_PAYLOAD,
        "talker220 payload {}",
        talker.data_end
    );
    expect_census("talker220", &talker.tensors, &census::talker220_census()?)?;
    let e2_cfg = config_at(tree, "e2/config.json", published_config::E2E_CONFIG)?;
    let readme = text_at(tree, "README.md")?;
    let steps = e2_cfg["steps"].as_i64().context("e2 steps")?;
    check_e2e_step_conflict(steps, &readme)?;
    require_substr("E2E/README.md", &readme, "Apache-2.0")?;
    let e2 = header_at(tree, "e2/model.safetensors")?;
    ensure!(e2.data_end == E2_PAYLOAD, "e2 payload {}", e2.data_end);
    expect_census("e2", &e2.tensors, &census::e2_model_census()?)?;
    check_e2_blocks(&e2_cfg, &e2.tensors)?;
    let hift = header_at(tree, "e2/hift.safetensors")?;
    ensure!(
        hift.data_end == HIFT_PAYLOAD,
        "hift payload {}",
        hift.data_end
    );
    expect_census("hift", &hift.tensors, &census::e2_hift_census()?)?;
    config_at(tree, "base/config.json", published_config::E2E_BASE)?;
    let base = check_base(tree)?;
    config_at(
        tree,
        "adapters/tag/adapter_config.json",
        published_config::E2E_ADAPTER,
    )?;
    let lora = header_at(tree, "adapters/tag/adapter_model.safetensors")?;
    ensure!(
        lora.data_end == LORA_PAYLOAD,
        "lora payload {}",
        lora.data_end
    );
    check_lora_on_bf16_base(&lora.tensors, &base)?;
    let voice = header_at(tree, "voices/chelsie.safetensors")?;
    ensure!(
        voice.data_end == CHELSIE_PAYLOAD,
        "chelsie payload {}",
        voice.data_end
    );
    expect_census("chelsie", &voice.tensors, &census::chelsie_census()?)
}
