use super::*;
use crate::checkpoint::{TensorManifest, TensorScope};
use crate::experts::disk::plan_spans;
use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::fs::FileExt;

fn hash_setup() -> EngramHashSetup {
    EngramHashSetup {
        schema: 1,
        layer_ids: vec![1, 14],
        config_sha256: "a".repeat(64),
        tokenizer_sha256: "b".repeat(64),
        tokenizer_vocab: 11,
        compressed_vocab: 10,
        pad_id: 2,
        token_map: vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0],
        multipliers: vec![vec![1, 3, 5, 7], vec![9, 11, 13, 15]],
        primes: vec![
            vec![vec![11, 13], vec![17, 19], vec![23, 29]],
            vec![vec![31, 37], vec![41, 43], vec![47, 53]],
        ],
        samples: Vec::new(),
    }
}

fn primes_from(start: u64, count: usize) -> Vec<u64> {
    let mut values = Vec::with_capacity(count);
    let mut candidate = (start + 1) | 1;
    while values.len() < count {
        if is_prime(candidate) {
            values.push(candidate);
        }
        candidate += 2;
    }
    values
}

fn wide_hash_setup() -> EngramHashSetup {
    let all = primes_from(15_999_999, 48);
    let mut setup = hash_setup();
    setup.tokenizer_vocab = 101;
    setup.compressed_vocab = 100;
    setup.pad_id = 2;
    setup.token_map = (0..100).chain([0]).collect();
    setup.multipliers = vec![vec![1, 3, 5, 7], vec![9, 11, 13, 15]];
    setup.primes = vec![
        (0..3)
            .map(|index| all[index * 8..(index + 1) * 8].to_vec())
            .collect(),
        (3..6)
            .map(|index| all[index * 8..(index + 1) * 8].to_vec())
            .collect(),
    ];
    setup
}

#[test]
fn hash_history_blocks_boundary_and_image_span() -> Result<()> {
    let mut history = NgramHistory::new(hash_setup(), 8)?;
    let ids = [1u32, 2, 3, 4, 5, 6];
    let mask = [true, false, true, true, false, true];
    let hashes = history.prepare(&ids, 0, Some(&mask))?;
    let width = 6;
    let boundary = hashes[0][0..width].to_vec();
    let blocked_image = hashes[0][width..2 * width].to_vec();
    ensure!(
        hashes[0][4 * width..5 * width] == blocked_image,
        "image positions hash differently: {blocked_image:?} != {:?}",
        hashes[0][4 * width..5 * width].to_vec()
    );
    ensure!(
        blocked_image != boundary,
        "an image position hashes like a sequence boundary"
    );
    ensure!(hashes[0] != hashes[1], "engram layers did not separate");
    Ok(())
}

#[test]
fn hash_history_continues_across_prepare_boundaries() -> Result<()> {
    let shared = hash_setup();
    let mut split = NgramHistory::new(shared.clone(), 4)?;
    let first = split.prepare(&[1, 2, 3], 0, None)?;
    let second = split.prepare(&[4], 3, None)?;
    let mut whole = NgramHistory::new(shared, 4)?;
    let reference = whole.prepare(&[1, 2, 3, 4], 0, None)?;
    ensure!(
        first[0][..12].to_vec() == reference[0][..12].to_vec()
            && first[1][..12].to_vec() == reference[1][..12].to_vec(),
        "split prefill prefix differs from whole prefill"
    );
    ensure!(
        reference[1][18..24] == second[1],
        "layer-14 split continuation differs from whole prefill: {:?} != {:?}",
        second[1].to_vec(),
        reference[1][18..24].to_vec()
    );
    ensure!(
        reference[0][18..24] == second[0],
        "split continuation differs from whole prefill: {:?} != {:?}",
        second[0].to_vec(),
        reference[0][18..24].to_vec()
    );
    let mut candidate = NgramHistory::new(hash_setup(), 8)?;
    candidate.prepare(&[1, 2], 0, None)?;
    let mut checkpoint = HistoryCheckpoint::new(4)?;
    checkpoint.save(&candidate, 2, 4)?;
    candidate.prepare(&[3, 4, 5, 6], 2, None)?;
    let mut expected = NgramHistory::new(hash_setup(), 8)?;
    expected.prepare(&[1, 2, 3, 4], 0, None)?;
    assert_ne!(candidate.initialized, expected.initialized);
    checkpoint.select(&mut candidate, 2)?;
    assert_eq!(candidate.compressed, expected.compressed);
    assert_eq!(candidate.initialized, expected.initialized);
    checkpoint.select(&mut candidate, 0)?;
    let mut original = NgramHistory::new(hash_setup(), 8)?;
    original.prepare(&[1, 2], 0, None)?;
    assert_eq!(candidate.compressed, original.compressed);
    assert_eq!(candidate.initialized, original.initialized);
    assert!(checkpoint.select(&mut candidate, 5).is_err());
    Ok(())
}

fn entry(dtype: Dtype, shape: Vec<usize>, offset: u64) -> TensorEntry {
    let bytes = shape.iter().product::<usize>();
    TensorEntry {
        dtype,
        shape,
        shard: "table.bin".into(),
        bytes,
        load: false,
        data_start: 8,
        data_offsets: [offset, offset + bytes as u64],
        scope: TensorScope::Text,
        layer: Some(1),
        role: "engram.embed.weight".into(),
        scale_name: None,
        quant: None,
        swap_halves: false,
    }
}

#[test]
fn manifest_layout_keeps_published_native_extents() -> Result<()> {
    let mut manifest = TensorManifest {
        entries: BTreeMap::new(),
        resident_bytes: 0,
    };
    manifest.entries.insert(
        "layers.1.engram.embed.weight".into(),
        entry(Dtype::F8_E4M3, vec![384_006_168, 256], 17),
    );
    manifest.entries.insert(
        "layers.1.engram.embed.scale".into(),
        entry(Dtype::F8_E8M0, vec![384_006_168, 8], 98_305_579_025),
    );
    let layout = NativeTableLayout::from_manifest(&manifest, &[1, 14], 0, 256, 8)?;
    ensure!(layout.rows == 384_006_168);
    ensure!(layout.weight.offset == 25 && layout.scale.offset == 98_305_579_033);
    Ok(())
}

#[test]
fn native_lfu_is_bounded_and_deterministic() -> Result<()> {
    let mut lfu = NativeLfu::new(2);
    let a = CacheKey { layer: 0, row: 1 };
    let b = CacheKey { layer: 0, row: 2 };
    let c = CacheKey { layer: 1, row: 3 };
    lfu.insert(a, vec![1; ENGRAM_NATIVE_ROW_BYTES])?;
    lfu.insert(b, vec![2; ENGRAM_NATIVE_ROW_BYTES])?;
    ensure!(lfu.get(a)?.is_some());
    ensure!(lfu.get(a)?.is_some());
    lfu.insert(c, vec![3; ENGRAM_NATIVE_ROW_BYTES])?;
    ensure!(lfu.get(a)?.is_some() && lfu.get(b)?.is_none());
    ensure!(lfu.len() == 2 && lfu.native_bytes() == 528);
    let mut oversize = NativeLfu::new(LFU_NONE as usize);
    ensure!(
        oversize
            .insert(a, vec![1; ENGRAM_NATIVE_ROW_BYTES])
            .is_err()
    );
    Ok(())
}

#[test]
#[ignore = "requires a filesystem supporting O_DIRECT"]
fn direct_service_returns_ordered_native_records() -> Result<()> {
    let root = std::env::temp_dir().join(format!(
        "flyingfish-engram-{}-{:?}",
        std::process::id(),
        std::time::SystemTime::now()
    ));
    std::fs::create_dir_all(&root)?;
    let result = (|| {
        let mut setup = wide_hash_setup();
        std::fs::write(root.join("config.json"), b"engram config")?;
        std::fs::write(root.join("tokenizer.json"), b"engram tokenizer")?;
        (setup.config_sha256, setup.tokenizer_sha256) = EngramHashSetup::model_fingerprints(&root)?;
        let layer_rows = setup.layer_rows()?;
        let ids = [1u32, 2, 3, 4];
        let mut hasher = NgramHistory::new(setup.clone(), ids.len())?;
        let selected = hasher.prepare(&ids, 0, None)?;
        let selected: Vec<BTreeSet<u64>> = selected
            .iter()
            .map(|rows| rows.iter().copied().chain([0]).collect())
            .collect();
        let mut manifest = TensorManifest {
            entries: BTreeMap::new(),
            resident_bytes: 0,
        };
        let mut expected = BTreeMap::new();
        let mut files = Vec::new();
        for (layer_index, layer_id) in [1u32, 14].into_iter().enumerate() {
            let name = format!("engram-{layer_id}.bin");
            let path = root.join(&name);
            let file = File::create(&path)?;
            let alignment = SpanReader::open(&path, true)?.alignment;
            let rows = u64::from(layer_rows[layer_index]);
            let weight_base = alignment - 8;
            let scale_base =
                (alignment + rows * ENGRAM_HEAD_DIM as u64).div_ceil(alignment) * alignment;
            let file_len = scale_base + rows * ENGRAM_SCALES as u64 + alignment;
            file.set_len(file_len)?;
            for row in selected[layer_index].iter().copied() {
                let native = native_record(row, layer_index as u8);
                file.write_all_at(
                    &native[..ENGRAM_HEAD_DIM],
                    alignment + row * ENGRAM_HEAD_DIM as u64,
                )?;
                file.write_all_at(
                    &native[ENGRAM_HEAD_DIM..],
                    scale_base + row * ENGRAM_SCALES as u64,
                )?;
                expected.insert((layer_index, u32::try_from(row)?), native);
            }
            file.sync_all()?;
            files.push(file);
            let mut weight = entry(
                Dtype::F8_E4M3,
                vec![rows as usize, ENGRAM_HEAD_DIM],
                weight_base,
            );
            weight.shard = name.clone();
            let mut scale = entry(
                Dtype::F8_E8M0,
                vec![rows as usize, ENGRAM_SCALES],
                scale_base - 8,
            );
            scale.shard = name;
            manifest
                .entries
                .insert(format!("layers.{layer_id}.engram.embed.weight"), weight);
            manifest
                .entries
                .insert(format!("layers.{layer_id}.engram.embed.scale"), scale);
        }
        drop(files);
        let capacity: usize = layer_rows.iter().map(|rows| *rows as usize).sum();
        let mut service = EngramService::open(&root, &manifest, setup, capacity, 4)?;
        let (ticket, first) = service.prepare(&ids, 0, None)?;
        ensure!(first.misses > 0, "first request did not read native rows");
        ensure!(
            first.direct_spans <= 2 * first.direct_row_reads,
            "merged spans exceed the per-row read bound: {first:?}"
        );
        for (layer_index, layer_id) in [(0usize, 1u32), (1, 14)] {
            let rows = ticket.take(layer_id)?;
            ensure!(rows.records.len() == ids.len() * rows.width * ENGRAM_NATIVE_ROW_BYTES);
            for row in 0..ids.len() {
                for column in 0..rows.width {
                    let hash = rows.hashes[row * rows.width + column];
                    let native = expected
                        .get(&(layer_index, hash as u32))
                        .with_context(|| format!("expected engram row {hash} is missing"))?;
                    let actual = rows.record(row, column)?.to_vec();
                    let difference = actual
                        .iter()
                        .zip(native)
                        .position(|(left, right)| left != right);
                    let offsets = service.tables[layer_index].native_offset(hash)?;
                    let mut disk_scale = [0u8; ENGRAM_SCALES];
                    File::open(root.join(format!("engram-{layer_id}.bin")))?
                        .read_exact_at(&mut disk_scale, offsets.1)?;
                    ensure!(
                        actual == native.as_slice(),
                        "native engram record layer={layer_id} row={row} column={column} hash={hash} offsets={offsets:?} differs at {difference:?}: actual={:?} disk_scale={disk_scale:?} expected={:?}",
                        &actual[248.min(actual.len())..],
                        &native[248.min(native.len())..]
                    );
                }
            }
        }
        service.reset();
        ensure!(
            ticket.take(1).is_err(),
            "reset retained an old engram ticket"
        );
        let (_, second) = service.prepare(&ids, 0, None)?;
        ensure!(
            second.misses == 0
                && second.cache_hits == second.unique_table_rows
                && second.direct_row_reads == 0,
            "native LFU did not serve the repeated request: {second:?}"
        );
        service.cache = NativeLfu::new(1);
        service.reset();
        let (evicted, _) = service.prepare(&ids, 0, None)?;
        for (layer_index, layer_id) in [1u32, 14].into_iter().enumerate() {
            let rows = evicted.take(layer_id)?;
            for (index, &hash) in rows.hashes.iter().enumerate() {
                ensure!(
                    rows.record(index / rows.width, index % rows.width)?
                        == expected[&(layer_index, hash as u32)],
                    "LFU eviction changed prepared native rows"
                );
            }
        }
        ensure!(service.cache.len() == 1, "LFU exceeded one-row capacity");
        Ok(())
    })();
    std::fs::remove_dir_all(&root)?;
    result
}

fn native_record(row: u64, layer: u8) -> Vec<u8> {
    (0..ENGRAM_NATIVE_ROW_BYTES)
        .map(|index| ((row % 251) as u32 + u32::from(layer) + index as u32 % 251) & 0xff)
        .map(|value| value as u8)
        .collect()
}

fn fingerprint_model_dir(setup: &mut EngramHashSetup) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "flyingfish-engram-model-{}-{:?}",
        std::process::id(),
        std::time::SystemTime::now()
    ));
    std::fs::create_dir_all(&dir).expect("create fingerprint model");
    std::fs::write(dir.join("config.json"), b"engram config").expect("write config");
    std::fs::write(dir.join("tokenizer.json"), b"engram tokenizer").expect("write tokenizer");
    let (config_sha256, tokenizer_sha256) =
        EngramHashSetup::model_fingerprints(&dir).expect("fingerprints");
    setup.config_sha256 = config_sha256;
    setup.tokenizer_sha256 = tokenizer_sha256;
    dir
}

fn sampled_setup() -> EngramHashSetup {
    let mut setup = hash_setup();
    let mask = [true, false, true, true];
    let mut hasher = NgramHistory::new(setup.clone(), 8).expect("history");
    let hashes = hasher
        .prepare(&[3u32, 5, 7, 9], 0, Some(&mask))
        .expect("sample hashes");
    setup.samples = vec![EngramHashSample {
        input_ids: vec![3, 5, 7, 9],
        start_position: 0,
        text_mask: Some(mask.to_vec()),
        hashes,
    }];
    setup
}

#[test]
fn hash_samples_catch_setup_mutants() -> Result<()> {
    let mut setup = sampled_setup();
    let model = fingerprint_model_dir(&mut setup);
    setup.validate_model(&model)?;
    setup.validate_samples(&model)?;
    let mut mapping = setup.clone();
    mapping.token_map[3] = 9;
    mapping.validate(&mapping.config_sha256, &mapping.tokenizer_sha256)?;
    assert!(
        mapping.validate_samples(&model).is_err(),
        "an altered compressed-token map escaped the recorded samples"
    );
    let mut multiplier = setup.clone();
    multiplier.multipliers[1][2] = 15;
    multiplier.validate(&multiplier.config_sha256, &multiplier.tokenizer_sha256)?;
    assert!(
        multiplier.validate_samples(&model).is_err(),
        "an altered layer multiplier escaped the recorded samples"
    );
    let mut primes = setup.clone();
    primes.primes[0][1][0] = 59;
    primes.validate(&primes.config_sha256, &primes.tokenizer_sha256)?;
    assert!(
        primes.validate_samples(&model).is_err(),
        "an altered prime escaped the recorded samples"
    );
    let mut offset = setup.clone();
    offset.primes[0][1][0] = 61;
    offset.validate(&offset.config_sha256, &offset.tokenizer_sha256)?;
    assert!(
        offset.validate_samples(&model).is_err(),
        "an altered bucket extent escaped the recorded samples"
    );
    Ok(())
}

#[test]
fn hash_offsets_give_each_size_and_head_a_disjoint_range() -> Result<()> {
    let setup = hash_setup();
    let history = NgramHistory::new(setup.clone(), 8)?;
    let offsets = setup.offsets()?;
    let rows = setup.layer_rows()?;
    let heads = setup.heads();
    let width = setup.hash_width();
    for (layer, layer_offsets) in offsets.iter().enumerate() {
        assert_eq!(layer_offsets.len(), width);
        let mut expected = 0u64;
        for (index, offset) in layer_offsets.iter().enumerate() {
            assert_eq!(*offset, expected, "layer {layer} index {index}");
            assert_eq!(
                history.buckets[layer * width + index].offset,
                expected,
                "flat bucket layer {layer} index {index}"
            );
            expected += setup.primes[layer][index / heads][index % heads];
        }
        assert_eq!(expected, u64::from(rows[layer]));
    }
    Ok(())
}

#[test]
fn hash_depends_on_prior_tokens_and_the_mask() -> Result<()> {
    let setup = sampled_setup();
    let mut hasher = NgramHistory::new(setup, 8)?;
    let base = hasher.prepare(&[3u32, 5, 7, 9], 0, None)?;
    hasher.reset();
    let prior = hasher.prepare(&[4u32, 5, 7, 9], 0, None)?;
    assert_ne!(base, prior, "a prior token did not change the hashes");
    hasher.reset();
    let masked = hasher.prepare(&[3u32, 5, 7, 9], 0, Some(&[true, false, true, true]))?;
    assert_ne!(base, masked, "an image span did not change the hashes");
    hasher.reset();
    let repeat = hasher.prepare(&[3u32, 5, 7, 9], 0, None)?;
    assert_eq!(base, repeat, "identical inputs produced different hashes");
    assert_eq!(
        base[0].len(),
        4 * 6,
        "hash width differs from (ngram-1)*heads"
    );
    Ok(())
}

#[test]
#[ignore = "publisher setup and RNG fixtures; set F3_HASH, F3_MODEL and F3_RNG"]
fn hash_record_reproduces_the_publisher_samples() -> Result<()> {
    #[derive(Deserialize)]
    struct MultiplierVector {
        seed: u64,
        bound: u64,
        pool: [u32; 4],
        seed_words: [u64; 4],
        state: String,
        increment: String,
        raw: Vec<u64>,
        bounded: Vec<u64>,
        consumed: usize,
        rejected: usize,
    }
    let rng = PathBuf::from(std::env::var("F3_RNG").context("F3_RNG is not set")?);
    let rng: serde_json::Value = serde_json::from_slice(&std::fs::read(rng)?)?;
    let vectors: Vec<MultiplierVector> = serde_json::from_value(rng["cases"].clone())?;
    ensure!(!vectors.is_empty(), "no multiplier reference vectors");
    let mut rejections = 0;
    for vector in vectors {
        ensure!(vector.bound > 0, "zero reference bound");
        ensure!(
            engram_seed_words(vector.seed) == (vector.pool, vector.seed_words),
            "Engram seed expansion differs for {}",
            vector.seed
        );
        let mut raw = EngramMultiplierStream::new(vector.seed);
        ensure!(
            raw.state == vector.state.parse::<u128>()?
                && raw.increment == vector.increment.parse::<u128>()?,
            "Engram initial multiplier state differs"
        );
        for word in &vector.raw {
            ensure!(
                raw.next_word() == *word,
                "Engram raw multiplier stream differs"
            );
        }
        let mut bounded = EngramMultiplierStream::new(vector.seed);
        for value in &vector.bounded {
            ensure!(
                bounded.bounded(vector.bound) == *value,
                "Engram bounded multiplier stream differs"
            );
        }
        let mut consumed = EngramMultiplierStream::new(vector.seed);
        for _ in 0..vector.consumed {
            consumed.next_word();
        }
        ensure!(
            bounded.state == consumed.state
                && vector.consumed == vector.bounded.len() + vector.rejected,
            "Engram rejected-draw consumption differs"
        );
        rejections += vector.rejected;
    }
    ensure!(
        rejections > 0,
        "multiplier reference did not exercise rejection"
    );
    let path = PathBuf::from(std::env::var("F3_HASH").context("F3_HASH is not set")?);
    let model = PathBuf::from(std::env::var("F3_MODEL").context("F3_MODEL is not set")?);
    let document: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    let setup = EngramHashSetup::read(
        &path,
        document["config_sha256"].as_str().context("config sha")?,
        document["tokenizer_sha256"]
            .as_str()
            .context("tokenizer sha")?,
    )?;
    setup.validate_model(&model)?;
    setup.validate_samples(&model)?;
    let mut derived = EngramHashSetup::derive(&model)?;
    let mut history = NgramHistory::new_for_model(derived.clone(), 40, &model)?;
    for sample in &setup.samples {
        history.reset();
        let hashes = history.prepare(
            &sample.input_ids,
            sample.start_position,
            sample.text_mask.as_deref(),
        )?;
        derived.samples.push(EngramHashSample {
            input_ids: sample.input_ids.clone(),
            start_position: sample.start_position,
            text_mask: sample.text_mask.clone(),
            hashes,
        });
    }
    let observed = serde_json::to_value(&derived)?;
    let expected = serde_json::to_value(&setup)?;
    for (field, value) in expected.as_object().context("setup is not an object")? {
        ensure!(
            observed.get(field) == Some(value),
            "derived Engram field {field} differs"
        );
    }
    derived.validate_samples(&model)?;
    let mut wrong_prime = derived.clone();
    wrong_prime.primes[0][0][0] += 1;
    ensure!(
        wrong_prime != derived
            && wrong_prime.validate_model(&model).is_err()
            && wrong_prime.validate_samples(&model).is_err(),
        "prime+1 control escaped Engram validation"
    );
    let rows = setup.layer_rows()?;
    for sample in &setup.samples {
        for (layer, hashes) in sample.hashes.iter().enumerate() {
            ensure!(
                hashes.iter().all(|hash| *hash < u64::from(rows[layer])),
                "sample hash outside the layer {layer} table of {} rows",
                rows[layer]
            );
        }
    }
    let mut mutant = setup.clone();
    mutant.samples[0].hashes[0][0] ^= 1;
    ensure!(
        mutant.validate_samples(&model).is_err(),
        "a mutated sample escaped validate_samples"
    );
    println!(
        "PASS ENGRAM_DERIVATION exact_fields=true token_map={} multipliers={} primes={} samples={} rejected_draws={rejections} prime_mutant_rejected=true",
        derived.token_map.len(),
        derived.multipliers.iter().map(Vec::len).sum::<usize>(),
        derived
            .primes
            .iter()
            .flat_map(|row| row.iter())
            .map(Vec::len)
            .sum::<usize>(),
        derived.samples.len()
    );
    Ok(())
}

#[test]
fn model_fingerprints_reject_a_wrong_tokenizer() -> Result<()> {
    let mut setup = sampled_setup();
    let model = fingerprint_model_dir(&mut setup);
    setup.validate_model(&model)?;
    let path = model.join("tokenizer.json");
    let mut bytes = std::fs::read(&path)?;
    bytes.push(b' ');
    std::fs::write(&path, bytes)?;
    let error = setup
        .validate_model(&model)
        .expect_err("a changed tokenizer matched the Engram record");
    assert!(
        error.to_string().contains("config/tokenizer fingerprint"),
        "wrong tokenizer error was {error}"
    );
    let _ = std::fs::remove_dir_all(&model);
    Ok(())
}

#[test]
#[ignore = "reads the official shards; set F3_MODEL and F3_FIXTURE"]
fn official_shards_return_the_recorded_native_bytes() -> Result<()> {
    let model = PathBuf::from(std::env::var("F3_MODEL").context("F3_MODEL is not set")?);
    let fixture = PathBuf::from(std::env::var("F3_FIXTURE").context("F3_FIXTURE is not set")?);
    let document: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixture.join("fixture.json"))?)?;
    for layer_id in [1u32, 14] {
        let entry = &document["rows"][layer_id.to_string()];
        let rows = entry["table_rows"].as_u64().context("fixture table rows")?;
        let ids: Vec<u64> = entry["row_ids"]
            .as_array()
            .context("fixture row ids")?
            .iter()
            .map(|value| value.as_u64().context("fixture row id"))
            .collect::<Result<Vec<_>>>()?;
        let shard = entry["shard"].as_str().context("fixture shard")?;
        let layout = NativeTableLayout {
            layer_id,
            layer_index: 0,
            rows,
            head_dim: ENGRAM_HEAD_DIM,
            scales: ENGRAM_SCALES,
            weight: NativeTensorLayout {
                shard: PathBuf::from(shard),
                offset: entry["weight_offset"].as_u64().context("weight offset")?,
                bytes: rows * ENGRAM_HEAD_DIM as u64,
            },
            scale: NativeTensorLayout {
                shard: PathBuf::from(shard),
                offset: entry["scale_offset"].as_u64().context("scale offset")?,
                bytes: rows * ENGRAM_SCALES as u64,
            },
        };
        let reader = SpanReader::open(&model.join(shard), true)?;
        let alignment = usize::try_from(reader.alignment).context("alignment")?;
        let mut buffer = AlignedBytes::new(DIRECT_SPAN_MAX as usize + 2 * alignment, alignment)?;
        let (native, spans) = layout.read_rows(&reader, &ids, &mut buffer)?;
        let recorded = std::fs::read(fixture.join(format!("native-layer{layer_id}.bin")))?;
        ensure!(
            recorded.len() == ids.len() * ENGRAM_NATIVE_ROW_BYTES,
            "fixture extent differs"
        );
        for (index, bytes) in native.iter().enumerate() {
            ensure!(
                bytes.as_slice()
                    == &recorded
                        [index * ENGRAM_NATIVE_ROW_BYTES..(index + 1) * ENGRAM_NATIVE_ROW_BYTES],
                "official row {} of layer {layer_id} differs from the recorded native bytes",
                ids[index]
            );
        }
        ensure!(spans <= 2 * ids.len(), "spans exceed the per-row bound");
        eprintln!(
            "layer {layer_id} rows={} spans={spans} alignment={alignment}",
            ids.len()
        );
    }
    Ok(())
}

#[test]
fn native_lfu_evicts_the_oldest_of_equal_frequency() -> Result<()> {
    let mut lfu = NativeLfu::new(2);
    let a = CacheKey { layer: 0, row: 1 };
    let b = CacheKey { layer: 0, row: 2 };
    let c = CacheKey { layer: 0, row: 3 };
    lfu.insert(a, vec![1; ENGRAM_NATIVE_ROW_BYTES])?;
    lfu.insert(b, vec![2; ENGRAM_NATIVE_ROW_BYTES])?;
    lfu.insert(c, vec![3; ENGRAM_NATIVE_ROW_BYTES])?;
    ensure!(
        lfu.get(a)?.is_none() && lfu.get(b)?.is_some() && lfu.get(c)?.is_some(),
        "the LFU did not evict the oldest entry of equal frequency"
    );
    Ok(())
}

#[test]
fn ticket_records_survive_cache_eviction() -> Result<()> {
    let setup = sampled_setup();
    let mut hasher = NgramHistory::new(setup, 8)?;
    let hashes = hasher.prepare(&[3u32, 5, 7, 9], 0, None)?;
    let width = 6;
    let mut records = vec![vec![0u8; 4 * width * ENGRAM_NATIVE_ROW_BYTES]; 2];
    let mut lfu = NativeLfu::new(1);
    for (layer, row_hashes) in hashes.iter().enumerate() {
        for (index, row) in row_hashes.iter().enumerate() {
            let key = CacheKey { layer, row: *row };
            if !lfu.entries.contains_key(&key) {
                lfu.insert(key, vec![layer as u8 + 1; ENGRAM_NATIVE_ROW_BYTES])?;
            }
            copy_record(&mut records[layer], index, lfu.get(key)?.context("row")?)?;
        }
    }
    let before = records.clone();
    for row in 0..8u64 {
        lfu.insert(
            CacheKey {
                layer: 0,
                row: 1000 + row,
            },
            vec![9; ENGRAM_NATIVE_ROW_BYTES],
        )?;
    }
    ensure!(lfu.len() == 1, "LFU capacity differs after eviction");
    ensure!(
        records == before,
        "ticket records changed when the cache evicted a row"
    );
    Ok(())
}

#[test]
fn span_plan_merges_one_aligned_block_and_clamps_the_tail() -> Result<()> {
    let adjacent = [(4096u64, 256u64), (4352, 256), (8192, 256)];
    let spans = plan_spans(&adjacent, 4096, 1 << 20, DIRECT_SPAN_MAX)?;
    assert_eq!(spans.len(), 2);
    assert_eq!((spans[0].begin, spans[0].end), (4096, 8192));
    assert_eq!((spans[0].first, spans[0].last), (0, 2));
    assert_eq!((spans[1].begin, spans[1].end), (8192, 12288));
    assert_eq!((spans[1].first, spans[1].last), (2, 3));
    let dense: Vec<(u64, u64)> = (0..16).map(|index| (index * 256, 256)).collect();
    assert_eq!(plan_spans(&dense, 4096, 1 << 16, DIRECT_SPAN_MAX)?.len(), 1);
    let tail = plan_spans(&[(0u64, 256u64)], 4096, 300, DIRECT_SPAN_MAX)?;
    assert_eq!((tail[0].begin, tail[0].end), (0, 300));
    assert!(plan_spans(&[(0u64, 256u64)], 4096, 200, DIRECT_SPAN_MAX).is_err());
    assert!(plan_spans(&[(0u64, 256u64)], 1000, 1 << 16, DIRECT_SPAN_MAX).is_err());
    Ok(())
}

#[test]
fn is_prime_handles_u64_extremes_and_carmichael_numbers() {
    assert!(!is_prime(0));
    assert!(!is_prime(1));
    assert!(is_prime(2));
    assert!(is_prime(3));
    assert!(!is_prime(4));
    assert!(is_prime(37));
    assert!(!is_prime(14_089));
    assert!(is_prime(1_000_000_007));
    assert!(!is_prime(561));
    assert!(!is_prime(1729));
    assert!(!is_prime(341_550_071_728_321));
    assert!(!is_prime(u64::MAX));
    assert!(is_prime(18_446_744_073_709_551_557));
    assert!(!is_prime(18_446_744_073_709_551_559));
}

#[test]
fn validate_rejects_negative_multiplier_oversized_ngram_and_row_overflow() -> Result<()> {
    let mut neg = hash_setup();
    neg.multipliers[0][1] = -3;
    assert!(
        neg.validate(&neg.config_sha256, &neg.tokenizer_sha256)
            .is_err()
    );

    let mut big_ngram = hash_setup();
    let primes_16 = primes_from(100, 32);
    big_ngram.multipliers = vec![vec![1; MAX_NGRAM + 1], vec![3; MAX_NGRAM + 1]];
    big_ngram.primes = vec![
        (0..MAX_NGRAM).map(|i| vec![primes_16[i]]).collect(),
        (0..MAX_NGRAM)
            .map(|i| vec![primes_16[MAX_NGRAM + i]])
            .collect(),
    ];
    assert!(
        big_ngram
            .validate(&big_ngram.config_sha256, &big_ngram.tokenizer_sha256)
            .is_err()
    );

    let mut overflow = hash_setup();
    overflow.primes[0][0][0] = 18_446_744_073_709_551_557;
    assert!(overflow.offsets().is_err());
    assert!(
        overflow
            .validate(&overflow.config_sha256, &overflow.tokenizer_sha256)
            .is_err()
    );

    let mut empty = hash_setup();
    empty.multipliers.clear();
    assert_eq!(empty.hash_width(), 0);
    Ok(())
}

#[test]
fn ngram_history_prepare_is_atomic_on_bad_token_and_missing_prior() -> Result<()> {
    let mut history = NgramHistory::new(hash_setup(), 8)?;
    history.prepare(&[1, 2], 0, None)?;
    let saved_c = history.compressed.clone();
    let saved_i = history.initialized.clone();
    assert!(history.prepare(&[3, 999, 4], 2, None).is_err());
    assert_eq!(history.compressed, saved_c);
    assert_eq!(history.initialized, saved_i);
    assert!(history.prepare(&[3, 4], 5, None).is_err());
    assert_eq!(history.compressed, saved_c);
    assert_eq!(history.initialized, saved_i);
    history.reset();
    assert!(history.initialized.iter().all(|&v| !v));
    assert!(history.compressed.iter().all(|&v| v == 0));
    Ok(())
}

#[test]
fn validate_samples_handles_empty_and_continuation_samples() -> Result<()> {
    let mut empty_setup = hash_setup();
    let model = fingerprint_model_dir(&mut empty_setup);
    empty_setup.validate_samples(&model)?;
    let mut bad_empty = empty_setup.clone();
    bad_empty.config_sha256 = "0".repeat(64);
    assert!(bad_empty.validate_samples(&model).is_err());

    let mut cont = empty_setup.clone();
    let mut hasher = NgramHistory::new(cont.clone(), 8)?;
    let first = hasher.prepare(&[1, 2, 3], 0, None)?;
    let second = hasher.prepare(&[4, 5], 3, None)?;
    cont.samples = vec![
        EngramHashSample {
            input_ids: vec![1, 2, 3],
            start_position: 0,
            text_mask: None,
            hashes: first,
        },
        EngramHashSample {
            input_ids: vec![4, 5],
            start_position: 3,
            text_mask: None,
            hashes: second,
        },
    ];
    cont.validate_samples(&model)?;
    let _ = std::fs::remove_dir_all(&model);
    Ok(())
}

#[test]
fn history_checkpoint_select_is_monotonic() -> Result<()> {
    let mut history = NgramHistory::new(hash_setup(), 8)?;
    history.prepare(&[1, 2], 0, None)?;
    let mut cp = HistoryCheckpoint::new(4)?;
    cp.save(&history, 2, 4)?;
    history.prepare(&[3, 4, 5, 6], 2, None)?;
    cp.select(&mut history, 2)?;
    assert!(cp.select(&mut history, 3).is_err());
    cp.select(&mut history, 1)?;
    assert!(cp.select(&mut history, 2).is_err());
    Ok(())
}

#[test]
fn manifest_and_record_bounds_reject_corrupt_extents() -> Result<()> {
    let mut manifest = TensorManifest {
        entries: BTreeMap::new(),
        resident_bytes: 0,
    };
    let mut weight = entry(Dtype::F8_E4M3, vec![4, ENGRAM_HEAD_DIM], 0);
    weight.bytes = 128;
    weight.data_offsets = [0, 128];
    manifest
        .entries
        .insert("layers.1.engram.embed.weight".into(), weight);
    manifest.entries.insert(
        "layers.1.engram.embed.scale".into(),
        entry(Dtype::F8_E8M0, vec![4, ENGRAM_SCALES], 2048),
    );
    assert!(
        NativeTableLayout::from_manifest(&manifest, &[1], 0, ENGRAM_HEAD_DIM, ENGRAM_SCALES)
            .is_err()
    );
    assert!(NativeTableLayout::from_manifest(&manifest, &[1], 0, 128, 4).is_err());

    let short = EngramNativeRows {
        generation: 0,
        layer_id: 1,
        start_position: 0,
        rows: 2,
        width: 2,
        text_mask: &[true, true],
        hashes: &[0, 1, 2, 3],
        records: &[0u8; ENGRAM_NATIVE_ROW_BYTES],
    };
    assert!(short.record(0, 0).is_ok());
    assert!(short.record(0, 1).is_err());
    Ok(())
}

#[test]
fn barrett_modulo_matches_exact_division_across_extremes() -> Result<()> {
    let primes = [
        2u64,
        3,
        11,
        251,
        65_537,
        16_000_057,
        (1u64 << 32) + 15,
        (1u64 << 63) + 29,
        18_446_744_073_709_551_557,
    ];
    for p in primes {
        let offset = if p < u64::MAX - 1000 { 1000 } else { 0 };
        let bm = BucketMod::new(p, offset)?;
        let mut xs = vec![0u64, 1, 2, p - 1, p, u64::MAX / 2, u64::MAX - 1, u64::MAX];
        if let Some(p1) = p.checked_add(1) {
            xs.push(p1);
        }
        if let Some(p2) = p.checked_mul(2) {
            xs.push(p2.saturating_sub(1));
            xs.push(p2);
        }
        let mut rng = 0x1234_5678_9abc_def0u64;
        for _ in 0..64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            xs.push(rng);
        }
        for x in xs {
            assert_eq!(bm.hash(x), offset + (x % p), "p={p} x={x}");
        }
    }
    Ok(())
}

#[test]
fn native_lfu_matches_btreeset_reference_under_randomized_workload() -> Result<()> {
    struct RefLfu {
        cap: usize,
        clock: u64,
        entries: HashMap<CacheKey, (Vec<u8>, u64, u64)>,
        order: BTreeSet<(u64, u64, CacheKey)>,
    }
    impl RefLfu {
        fn new(cap: usize) -> Self {
            Self {
                cap,
                clock: 0,
                entries: HashMap::new(),
                order: BTreeSet::new(),
            }
        }
        fn touch(&mut self, key: CacheKey) -> bool {
            let Some((_, freq, last)) = self.entries.get_mut(&key) else {
                return false;
            };
            self.clock += 1;
            self.order.remove(&(*freq, *last, key));
            *freq = freq.saturating_add(1);
            *last = self.clock;
            self.order.insert((*freq, *last, key));
            true
        }
        fn get(&mut self, key: CacheKey) -> Option<&[u8]> {
            if !self.touch(key) {
                return None;
            }
            self.entries.get(&key).map(|(v, _, _)| v.as_slice())
        }
        fn insert(&mut self, key: CacheKey, val: Vec<u8>) {
            if self.entries.contains_key(&key) {
                self.touch(key);
                return;
            }
            if self.cap == 0 {
                return;
            }
            while self.entries.len() >= self.cap {
                let victim = *self.order.iter().next().expect("nonempty");
                self.order.remove(&victim);
                self.entries.remove(&victim.2);
            }
            self.clock += 1;
            self.order.insert((1, self.clock, key));
            self.entries.insert(key, (val, 1, self.clock));
        }
    }

    for cap in [0usize, 1, 2, 7, 32] {
        let mut fast = NativeLfu::new(cap);
        let mut reference = RefLfu::new(cap);
        let mut state = 0xdead_beef_cafe_0001u64 ^ (cap as u64);
        for step in 0..2000u64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let key = CacheKey {
                layer: (state as usize) & 1,
                row: (state >> 4) % 48,
            };
            if (state >> 16) & 3 != 0 {
                let a = fast.get(key)?.map(<[u8]>::to_vec);
                let b = reference.get(key).map(<[u8]>::to_vec);
                assert_eq!(a, b, "cap={cap} step={step} get mismatch");
            } else {
                let payload = vec![((step ^ key.row) & 0xff) as u8; ENGRAM_NATIVE_ROW_BYTES];
                fast.insert_slice(key, &payload)?;
                reference.insert(key, payload);
            }
            assert_eq!(fast.len(), reference.entries.len(), "cap={cap} step={step}");
        }
    }
    Ok(())
}

#[test]
fn normalize_ascii_matches_tokenizers_normalizer() -> Result<()> {
    use tokenizers::{NormalizedString, Normalizer};
    let normalizer: tokenizers::normalizers::NormalizerWrapper =
        serde_json::from_value(serde_json::json!({
            "type": "Sequence", "normalizers": [
                {"type":"NFKC"}, {"type":"NFD"}, {"type":"StripAccents"}, {"type":"Lowercase"},
                {"type":"Replace", "pattern":{"Regex":"[ \\t\\r\\n]+"}, "content":" "},
                {"type":"Replace", "pattern":{"Regex":"^ $"}, "content":"\u{e000}"},
                {"type":"Strip", "strip_left":true, "strip_right":true},
                {"type":"Replace", "pattern":{"String":"\u{e000}"}, "content":" "}
            ]
        }))?;
    let mut cases: Vec<String> = vec![
        "".into(),
        " ".into(),
        "   \t\r\n  ".into(),
        "  Hello \t WORLD\n ".into(),
        "FooBar123!@#".into(),
        "\tA  B\r\nC ".into(),
    ];
    for b in 0u8..128 {
        if b != 0x0b && b != 0x0c {
            cases.push((b as char).to_string());
        }
    }
    for case in &cases {
        let mut expected = NormalizedString::from(case.as_str());
        normalizer
            .normalize(&mut expected)
            .map_err(|e| anyhow::anyhow!("normalize: {e}"))?;
        assert_eq!(normalize_ascii(case), expected.get(), "case={case:?}");
    }
    Ok(())
}

#[test]
fn service_prepare_single_row_rollback_and_ragged_setup() -> Result<()> {
    let mut ragged_mult = hash_setup();
    ragged_mult.multipliers[1].pop();
    assert!(NgramHistory::new(ragged_mult, 4).is_err());
    let mut ragged_ngram = hash_setup();
    ragged_ngram.primes[1].pop();
    assert!(NgramHistory::new(ragged_ngram, 4).is_err());
    let mut ragged_heads = hash_setup();
    ragged_heads.primes[1][0].pop();
    assert!(NgramHistory::new(ragged_heads, 4).is_err());

    let root = std::env::temp_dir().join(format!(
        "flyingfish-engram-single-{}-{:?}",
        std::process::id(),
        std::time::SystemTime::now()
    ));
    std::fs::create_dir_all(&root)?;
    let result = (|| -> Result<()> {
        std::fs::write(root.join("config.json"), b"engram config")?;
        std::fs::write(root.join("tokenizer.json"), b"engram tokenizer")?;
        let mut setup = hash_setup();
        (setup.config_sha256, setup.tokenizer_sha256) = EngramHashSetup::model_fingerprints(&root)?;
        let layer_rows = setup.layer_rows()?;
        let ids = [1u32, 2, 3, 4];
        let mut hasher = NgramHistory::new(setup.clone(), ids.len())?;
        let selected = hasher.prepare(&ids, 0, None)?;
        let selected: Vec<BTreeSet<u64>> = selected
            .iter()
            .map(|rows| rows.iter().copied().chain([0]).collect())
            .collect();
        let mut manifest = TensorManifest {
            entries: BTreeMap::new(),
            resident_bytes: 0,
        };
        let mut expected = BTreeMap::new();
        for (layer_index, layer_id) in [1u32, 14].into_iter().enumerate() {
            let name = format!("engram-{layer_id}.bin");
            let path = root.join(&name);
            let file = File::create(&path)?;
            let alignment = SpanReader::open(&path, false)?.alignment;
            let rows = u64::from(layer_rows[layer_index]);
            let weight_base = alignment - 8;
            let scale_base =
                (alignment + rows * ENGRAM_HEAD_DIM as u64).div_ceil(alignment) * alignment;
            let file_len = scale_base + rows * ENGRAM_SCALES as u64 + alignment;
            file.set_len(file_len)?;
            for row in selected[layer_index].iter().copied() {
                let native = native_record(row, layer_index as u8);
                file.write_all_at(
                    &native[..ENGRAM_HEAD_DIM],
                    alignment + row * ENGRAM_HEAD_DIM as u64,
                )?;
                file.write_all_at(
                    &native[ENGRAM_HEAD_DIM..],
                    scale_base + row * ENGRAM_SCALES as u64,
                )?;
                expected.insert((layer_index, u32::try_from(row)?), native);
            }
            let mut weight = entry(
                Dtype::F8_E4M3,
                vec![rows as usize, ENGRAM_HEAD_DIM],
                weight_base,
            );
            weight.shard = name.clone();
            let mut scale = entry(
                Dtype::F8_E8M0,
                vec![rows as usize, ENGRAM_SCALES],
                scale_base - 8,
            );
            scale.shard = name;
            manifest
                .entries
                .insert(format!("layers.{layer_id}.engram.embed.weight"), weight);
            manifest
                .entries
                .insert(format!("layers.{layer_id}.engram.embed.scale"), scale);
        }
        let capacity: usize = layer_rows.iter().map(|rows| *rows as usize).sum();
        let mut service =
            EngramService::open_with_direct(&root, &manifest, setup, capacity, 4, false)?;
        let (single_cold, cold_report) = service.prepare(&ids[..1], 0, None)?;
        ensure!(
            cold_report.rows == 1 && cold_report.misses > 0 && cold_report.cache_hits == 0,
            "single-row cold prepare did not record misses: {cold_report:?}"
        );
        for (layer_index, layer_id) in [(0usize, 1u32), (1, 14)] {
            let rows = single_cold.take(layer_id)?;
            for column in 0..rows.width {
                let hash = rows.hashes[column];
                ensure!(
                    rows.record(0, column)? == expected[&(layer_index, hash as u32)].as_slice(),
                    "single-row cold prepare mismatch on layer {layer_id}"
                );
            }
        }
        let (single_warm, warm_report) = service.prepare(&ids[..1], 0, None)?;
        ensure!(
            warm_report.rows == 1
                && warm_report.misses == 0
                && warm_report.cache_hits == warm_report.unique_table_rows
                && warm_report.direct_row_reads == 0,
            "single-row warm prepare did not hit cache: {warm_report:?}"
        );
        for (layer_index, layer_id) in [(0usize, 1u32), (1, 14)] {
            let rows = single_warm.take(layer_id)?;
            for column in 0..rows.width {
                let hash = rows.hashes[column];
                ensure!(
                    rows.record(0, column)? == expected[&(layer_index, hash as u32)].as_slice(),
                    "single-row warm prepare mismatch on layer {layer_id}"
                );
            }
        }
        service.cache = NativeLfu::new(capacity);
        let saved_compressed = service.history.compressed.clone();
        let saved_initialized = service.history.initialized.clone();
        let saved_high_water = service.history.high_water;
        let saved_rows = service.tables[0].rows;
        service.tables[0].rows = 0;
        ensure!(
            service.prepare(&ids[1..], 1, None).is_err(),
            "forced table bounds failure must fail prepare"
        );
        service.tables[0].rows = saved_rows;
        ensure!(
            service.history.compressed == saved_compressed
                && service.history.initialized == saved_initialized
                && service.history.high_water == saved_high_water,
            "failed prepare did not roll back history state"
        );
        Ok(())
    })();
    std::fs::remove_dir_all(&root)?;
    result
}
