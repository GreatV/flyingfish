use super::*;
use crate::checkpoint::{TensorEntry, TensorManifest, TensorScope};
use crate::experts::catalogue::ExpertGeometry;
use std::collections::BTreeMap;

std::thread_local! {
    pub(super) static ALIGNED_ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

use crate::test_support::expert_geometry_4 as geometry;

fn entry(role: &str, shape: Vec<usize>, shard: &str, start: u64, len: u64) -> TensorEntry {
    TensorEntry {
        dtype: safetensors::Dtype::BF16,
        shape,
        shard: shard.into(),
        bytes: len as usize,
        load: true,
        data_start: 0,
        data_offsets: [start, start + len],
        scope: TensorScope::Text,
        layer: None,
        role: role.into(),
        scale_name: None,
        quant: None,
        swap_halves: false,
    }
}

fn manifest(gate_shard: &str, down_shard: &str) -> TensorManifest {
    let gate = 4 * 8 * 8 * 2u64;
    let down = 4 * 8 * 4 * 2u64;
    let mut entries = BTreeMap::new();
    for layer in 0..2u32 {
        let base = u64::from(layer) * (gate + down);
        entries.insert(
            format!("model.language_model.layers.{layer}.mlp.experts.gate_up_proj"),
            entry(
                "mlp.experts.gate_up_proj",
                vec![4, 8, 8],
                gate_shard,
                base,
                gate,
            ),
        );
        let down_start = if gate_shard == down_shard {
            base + gate
        } else {
            base
        };
        entries.insert(
            format!("model.language_model.layers.{layer}.mlp.experts.down_proj"),
            entry(
                "mlp.experts.down_proj",
                vec![4, 8, 4],
                down_shard,
                down_start,
                down,
            ),
        );
    }
    TensorManifest {
        entries,
        resident_bytes: 0,
    }
}

fn fp8_entry(
    role: &str,
    dtype: safetensors::Dtype,
    shape: Vec<usize>,
    shard: &str,
    start: u64,
    len: u64,
) -> TensorEntry {
    TensorEntry {
        dtype,
        shape,
        shard: shard.into(),
        bytes: len as usize,
        load: true,
        data_start: 0,
        data_offsets: [start, start + len],
        scope: TensorScope::Text,
        layer: None,
        role: role.into(),
        scale_name: None,
        quant: None,
        swap_halves: false,
    }
}

fn fp8_manifest(geometry: ExpertGeometry) -> TensorManifest {
    let mut entries = BTreeMap::new();
    let mut next = 0u64;
    for layer in 0..geometry.layers {
        for expert in 0..geometry.experts {
            let name = |role: &str| {
                format!("model.language_model.layers.{layer}.mlp.experts.{expert}.{role}")
            };
            for (role, dtype, shape) in [
                (
                    "gate_proj.weight",
                    safetensors::Dtype::F8_E4M3,
                    vec![geometry.intermediate as usize, geometry.hidden as usize],
                ),
                (
                    "up_proj.weight",
                    safetensors::Dtype::F8_E4M3,
                    vec![geometry.intermediate as usize, geometry.hidden as usize],
                ),
                (
                    "down_proj.weight",
                    safetensors::Dtype::F8_E4M3,
                    vec![geometry.hidden as usize, geometry.intermediate as usize],
                ),
                (
                    "gate_proj.weight_scale",
                    safetensors::Dtype::BF16,
                    vec![geometry.intermediate as usize, 1],
                ),
                (
                    "up_proj.weight_scale",
                    safetensors::Dtype::BF16,
                    vec![geometry.intermediate as usize, 1],
                ),
                (
                    "down_proj.weight_scale",
                    safetensors::Dtype::BF16,
                    vec![geometry.hidden as usize, 1],
                ),
            ] {
                let elements: usize = shape.iter().product();
                let len = elements as u64
                    * match dtype {
                        safetensors::Dtype::BF16 => 2,
                        _ => 1,
                    };
                entries.insert(
                    name(role),
                    fp8_entry(role, dtype, shape, "fp8-0.safetensors", next, len),
                );
                next += len;
            }
        }
    }
    TensorManifest {
        entries,
        resident_bytes: 0,
    }
}

fn pattern(bytes: usize, salt: usize) -> Vec<u8> {
    (0..bytes)
        .map(|i| ((i * 37 + i / 251 + salt) % 256) as u8)
        .collect()
}

struct TempDir(std::path::PathBuf);

impl TempDir {
    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn temp_dir(tag: &str) -> Result<TempDir> {
    temp_dir_at(&std::env::temp_dir(), tag)
}

fn temp_dir_at(root: &std::path::Path, tag: &str) -> Result<TempDir> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let dir = root.join(format!(
        "flyingfish-disk-{}-{}-{}",
        std::process::id(),
        tag,
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir)?;
    Ok(TempDir(dir))
}

fn staged(gate_shard: &str, down_shard: &str) -> Result<(TempDir, ExpertCatalogue)> {
    let dir = temp_dir("ranges")?;
    std::fs::write(dir.path().join(gate_shard), pattern(1536, 0))?;
    if down_shard != gate_shard {
        std::fs::write(dir.path().join(down_shard), pattern(1536, 91))?;
    }
    let catalogue = ExpertCatalogue::from_manifest(
        &manifest(gate_shard, down_shard),
        geometry(),
        crate::model_spec::ExpertFormat::Bf16,
    )?;
    Ok((dir, catalogue))
}

#[test]
fn reads_native_ranges_at_the_catalogue_offsets() -> Result<()> {
    assert!(AlignedSlot::new(0, RING_ALIGN).is_err());
    let (dir, catalogue) = staged("shard-0.safetensors", "shard-0.safetensors")?;
    let pattern = pattern(1536, 0);
    let reader = DiskReader::open(&catalogue, dir.path(), 2)?;
    for (layer, expert) in [(0u32, 0u32), (0, 3), (1, 0), (1, 3)] {
        let slot = reader.read_expert(layer, expert, &catalogue, catalogue.slot_bytes())?;
        {
            let values = reader.values(slot)?;
            assert_eq!(values.len(), 96);
            let layer_base = layer as usize * 768;
            let gate = layer_base + expert as usize * 128;
            let down = layer_base + 512 + expert as usize * 64;
            for (index, value) in values.iter().enumerate() {
                let byte = if index < 64 {
                    gate + index * 2
                } else {
                    down + (index - 64) * 2
                };
                assert_eq!(
                    value.to_bits(),
                    u16::from_le_bytes([pattern[byte], pattern[byte + 1]]),
                    "layer {layer} expert {expert} element {index}"
                );
            }
        }
    }
    Ok(())
}

fn require_outstanding(in_flight: usize, misses: usize) -> Result<()> {
    ensure!(
        in_flight == misses,
        "in-flight {in_flight} covers {misses} misses"
    );
    Ok(())
}

fn expert_bytes(
    reader: &DiskReader,
    slot: u32,
    file: &[u8],
    layer: u32,
    expert: u32,
) -> Result<Vec<u8>> {
    let values = reader.values(slot)?;
    let mut bytes = Vec::with_capacity(values.len() * 2);
    for value in values.iter() {
        bytes.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    let layer_base = layer as usize * 768;
    let gate = layer_base + expert as usize * 128;
    let down = layer_base + 512 + expert as usize * 64;
    let mut expected = Vec::with_capacity(bytes.len());
    for index in 0..values.len() {
        let at = if index < 64 {
            gate + index * 2
        } else {
            down + (index - 64) * 2
        };
        expected.extend_from_slice(&file[at..at + 2]);
    }
    assert_eq!(bytes, expected, "layer {layer} expert {expert}");
    Ok(bytes)
}

#[test]
fn one_layer_misses_stay_outstanding() -> Result<()> {
    struct ResetFlight;
    impl Drop for ResetFlight {
        fn drop(&mut self) {
            #[cfg(feature = "cuda")]
            super::READ_CENSUS.with(|records| *records.borrow_mut() = None);
            super::flight::TRACK.set(false);
            super::flight::force_serial(false);
            super::flight::hold(0);
            super::flight::reset();
        }
    }
    let _reset = ResetFlight;
    super::flight::TRACK.set(true);
    let (dir, catalogue) = staged("shard-0.safetensors", "shard-0.safetensors")?;
    let file = pattern(1536, 0);
    let catalogue = std::sync::Arc::new(catalogue);
    let reader = DiskReader::open(&catalogue, dir.path(), 2)?;
    super::flight::reset();
    super::flight::hold(2);
    super::flight::force_serial(false);
    #[cfg(feature = "cuda")]
    super::READ_CENSUS.with(|records| *records.borrow_mut() = Some(Vec::new()));
    let slots = reader.read_experts(0, &[0, 1], &catalogue)?;
    #[cfg(feature = "cuda")]
    {
        let reads = super::READ_CENSUS
            .with(|records| records.borrow_mut().take())
            .context("worker file census missing")?;
        let bytes: u64 = reads
            .iter()
            .map(|read| read["logical_bytes"].as_u64().expect("read bytes"))
            .sum();
        assert_eq!(bytes, 2 * catalogue.slot_bytes());
        assert!(reads.iter().all(
            |read| read["catalogue_experts"] == catalogue.geometry().experts && read["layer"] == 0
        ));
        for expert in [0, 1] {
            assert!(reads.iter().any(|read| read["expert"] == expert));
        }
        println!(
            "PASS native_worker_census reads={} logical_bytes={bytes} calling_thread_collected=true",
            reads.len()
        );
    }
    let together = super::flight::max_in_flight();
    require_outstanding(together, 2)?;
    expert_bytes(&reader, slots[0], &file, 0, 0)?;
    expert_bytes(&reader, slots[1], &file, 0, 1)?;
    super::flight::reset();
    super::flight::hold(0);
    super::flight::force_serial(true);
    let serial_slots = reader.read_experts(0, &[0, 1], &catalogue)?;
    let serial = super::flight::max_in_flight();
    let rejected = require_outstanding(serial, 2);
    assert!(
        rejected.is_err(),
        "depth-1 mutant reported in-flight {serial}"
    );
    expert_bytes(&reader, serial_slots[0], &file, 0, 0)?;
    expert_bytes(&reader, serial_slots[1], &file, 0, 1)?;
    super::flight::force_serial(false);
    super::flight::hold(0);
    super::flight::reset();
    let (two_shards, bf16_catalogue) = staged("gate.safetensors", "down.safetensors")?;
    check_cold_host_fill(&two_shards, &bf16_catalogue)?;
    let fp8_dir = temp_dir("host-fill-fp8")?;
    let geometry = ExpertGeometry {
        hidden: 16,
        intermediate: 8,
        ..geometry()
    };
    let manifest = fp8_manifest(geometry);
    let length = manifest
        .entries
        .values()
        .map(|e| e.data_offsets[1])
        .max()
        .context("empty FP8 host fill")?;
    std::fs::write(
        fp8_dir.path().join("fp8-0.safetensors"),
        pattern(length as usize, 53),
    )?;
    let fp8 = ExpertCatalogue::from_manifest(
        &manifest,
        geometry,
        crate::model_spec::ExpertFormat::Fp8W8a16,
    )?;
    check_cold_host_fill(&fp8_dir, &fp8)?;
    println!(
        "PASS cold_host_fill formats=BF16,FP8 block_ids=5 peak_workers=2 serial_control=1 failed_batch_reclaimed=true byte_mismatches=0"
    );
    println!(
        "PASS layer_reads_outstanding misses=2 in_flight={together} depth1_in_flight={serial} depth1_rejected=true"
    );
    Ok(())
}

fn check_cold_host_fill(dir: &TempDir, catalogue: &ExpertCatalogue) -> Result<()> {
    use crate::experts::{
        arena::HostBlocks,
        plan::{Tier, cohort_capacity},
        runtime::{LoadInputs, Residency},
    };
    let geometry = catalogue.geometry();
    let size = catalogue.slot_bytes();
    let (plan, admission) = cohort_capacity(
        geometry,
        catalogue.layout().clone(),
        1,
        3 * size,
        12 * size,
        2,
        2,
    )?;
    assert_eq!((plan.host_blocks, plan.spare_blocks), (5, 1));
    let initial = vec![vec![0]; 2];
    let arena = HostBlocks::new(6, (size / 2) as usize)?;
    let reader = DiskReader::open(catalogue, dir.path(), 2)?;
    let load = || {
        Residency::load(LoadInputs {
            geometry,
            capacity: plan.clone(),
            admission,
            max_rows: 1,
            initial: &initial,
            host: Some(&arena),
            catalogue,
            reader: &reader,
        })
    };
    let busy = arena.claim(0)?;
    assert!(load().is_err());
    assert!(
        reader
            .ring
            .iter()
            .all(|slot| slot.state.get() == RingState::Free)
    );
    drop(busy);
    let shard = dir
        .path()
        .join(&owned_parts(catalogue, 0, 1)?[0].1.shard[..]);
    let saved = std::fs::read(&shard)?;
    std::fs::OpenOptions::new()
        .write(true)
        .open(&shard)?
        .set_len(0)?;
    let failure = load()
        .err()
        .context("short host read unexpectedly succeeded")?;
    assert!(format!("{failure:#}").contains("expert 1"), "{failure:#}");
    assert!(
        reader
            .ring
            .iter()
            .all(|slot| slot.state.get() == RingState::Free)
    );
    std::fs::write(shard, saved)?;
    for serial in [false, true] {
        super::flight::reset();
        super::flight::force_serial(serial);
        super::flight::hold(if serial { 0 } else { 2 });
        let (policy, report) = load()?;
        let peak = super::flight::max_in_flight();
        assert_eq!(peak, if serial { 1 } else { 2 });
        assert_eq!(report.host_bytes, 5 * size);
        for (id, (layer, expert)) in [(0, 1), (1, 1), (0, 2), (1, 2), (0, 3)]
            .into_iter()
            .enumerate()
        {
            assert_eq!(policy.ledger().tier(layer, expert)?, Tier::Host);
            assert_eq!(policy.host_block(layer, expert)?, id as u32);
            let slot = reader.read_expert(layer, expert, catalogue, size)?;
            let mut expected = vec![bf16::ZERO; (size / 2) as usize];
            reader.values(slot)?.copy_logical(&mut expected)?;
            let block = arena.lease(&[id as u32])?;
            assert!(
                block
                    .read(id as u32)?
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        assert!(
            reader
                .ring
                .iter()
                .all(|slot| slot.state.get() == RingState::Free)
        );
    }
    super::flight::force_serial(false);
    super::flight::hold(0);
    Ok(())
}

#[test]
fn disk_read_depth_is_top_k_without_a_block_queue() -> Result<()> {
    use std::os::linux::fs::MetadataExt;
    let mut root = None;
    for candidate in [std::env::temp_dir(), std::path::PathBuf::from("/dev/shm")] {
        if !candidate.is_dir() {
            continue;
        }
        let dev = std::fs::metadata(&candidate)?.st_dev();
        let node = std::path::PathBuf::from(format!(
            "/sys/dev/block/{}:{}",
            libc::major(dev),
            libc::minor(dev)
        ));
        if !node.exists() {
            root = Some(candidate);
            break;
        }
    }
    let root = root.context("no temp filesystem without a sysfs block queue")?;
    let dir = temp_dir_at(&root, "queue")?;
    let path = dir.path().join("payload");
    std::fs::write(&path, [1u8, 2, 3, 4])?;
    let dev = std::fs::metadata(&path)?.st_dev();
    let node = format!("/sys/dev/block/{}:{}", libc::major(dev), libc::minor(dev));
    assert!(
        !std::path::Path::new(&node).exists(),
        "{node} is a sysfs block queue"
    );
    assert_eq!(super::disk_read_depth(&path, 1)?, 1);
    assert_eq!(super::disk_read_depth(&path, 6)?, 6);
    assert_eq!(super::disk_read_depth(&path, 8)?, 8);
    assert_eq!(super::disk_read_depth(&path, 2048)?, 2048);
    assert!(super::disk_read_depth(&path, 0).is_err());
    println!("PASS disk_read_depth depth=top_k top_k=6,8 sysfs_block=absent");
    Ok(())
}

#[test]
fn gate_up_and_down_may_live_in_different_shards() -> Result<()> {
    let (dir, catalogue) = staged("gate.safetensors", "down.safetensors")?;
    let gate_pattern = pattern(1536, 0);
    let down_pattern = pattern(1536, 91);
    let reader = DiskReader::open(&catalogue, dir.path(), 1)?;
    let slot = reader.read_expert(0, 2, &catalogue, catalogue.slot_bytes())?;
    let values = reader.values(slot)?;
    for (index, value) in values.iter().enumerate() {
        let (pattern, byte) = if index < 64 {
            (&gate_pattern, 2 * 128 + index * 2)
        } else {
            (&down_pattern, 2 * 64 + (index - 64) * 2)
        };
        assert_eq!(
            value.to_bits(),
            u16::from_le_bytes([pattern[byte], pattern[byte + 1]]),
            "element {index}"
        );
    }
    Ok(())
}

fn compare_range_reads(
    reader: &DiskReader,
    ranges: &[(u64, NativeRange)],
    slot_bytes: usize,
    chunk: u64,
    row_bytes: u64,
) -> Result<(usize, usize)> {
    let mut expected = vec![0xa5; slot_bytes];
    let mut eligible = 0;
    let mut staged = 0;
    let mut staged_shards = 0;
    for (name, shard) in reader.shards.iter() {
        let indexes: Vec<_> = ranges
            .iter()
            .enumerate()
            .filter_map(|(i, (_, r))| (r.shard.as_ref() == name).then_some(i))
            .collect();
        let requests: Vec<_> = indexes
            .iter()
            .map(|&i| (ranges[i].1.offset, ranges[i].1.len))
            .collect();
        let needed = requests
            .iter()
            .map(|&(offset, len)| DiskReader::aligned_staging_bytes(offset, len, shard.alignment))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .max()
            .context("empty test shard")?;
        let mut staging = AlignedBytes::new(needed, shard.alignment as usize)?;
        shard.read_spans(&requests, chunk, &mut staging, |index, bytes| {
            let start = ranges[indexes[index]].0 as usize;
            expected[start..start + bytes.len()].copy_from_slice(bytes);
            Ok(())
        })?;
        let mut required = false;
        for span in shard.plan(&requests, chunk)? {
            if !shard.direct && span.last == span.first + 1 {
                eligible += 1;
            } else {
                staged += 1;
                required = true;
            }
        }
        staged_shards += usize::from(required);
    }
    let parts: Vec<_> = ranges
        .iter()
        .map(|(offset, native)| (*offset, native))
        .collect();
    let mut actual = vec![0xa5; slot_bytes];
    let before = ALIGNED_ALLOCATIONS.with(Cell::get);
    reader.read_parts(&parts, &mut actual, chunk)?;
    let allocations = ALIGNED_ALLOCATIONS.with(Cell::get) - before;
    assert_eq!(
        actual, expected,
        "native destination bytes differ from staged reads"
    );
    let staging = reader.staging.take();
    if staged == 0 {
        assert!(staging.is_none(), "single buffered spans allocated staging");
    } else {
        assert!(staging.is_some(), "gather/direct spans did not use staging");
    }
    reader.staging.set(staging);
    assert!(
        allocations <= staged_shards,
        "native staging grew within a shard: allocations={allocations} staged_shards={staged_shards}"
    );
    let mut shifted = parts;
    shifted[0].0 += row_bytes;
    actual.fill(0xa5);
    reader.read_parts(&shifted, &mut actual, chunk)?;
    assert_ne!(actual, expected, "one-row destination control escaped");
    println!(
        "PASS native_range_destination bytes={slot_bytes} eligible={eligible} staged={staged} staging_allocations={allocations} byte_mismatches=0 row_control={row_bytes} guards=true"
    );
    Ok((eligible, staged))
}

#[test]
fn span_planner_validates_coalesced_requests_before_io() -> Result<()> {
    let dir = temp_dir("span-followers")?;
    let path = dir.path().join("rows");
    let bytes = pattern(300, 13);
    std::fs::write(&path, &bytes)?;
    let reader = SpanReader::open(&path, false)?;
    let mut staging = AlignedBytes::new(4096, 4096)?;
    let requests = [(256, 32), (0, 16), (256, 32)];
    let spans = plan_spans(&requests, 4096, 300, 4096)?;
    assert_eq!(
        spans,
        [ReadSpan {
            begin: 0,
            end: 300,
            first: 0,
            last: 3
        }]
    );
    let mut seen = [0; 3];
    reader.read_spans(&requests, 4096, &mut staging, |index, data| {
        let (offset, len) = requests[index];
        assert_eq!(data, &bytes[offset as usize..(offset + len) as usize]);
        seen[index] += 1;
        Ok(())
    })?;
    assert_eq!(seen, [1; 3]);
    for invalid in [(128, 0), (256, 64), (u64::MAX, 2)] {
        let ranges = [(0, 16), invalid];
        assert!(plan_spans(&ranges, 4096, 300, 4096).is_err());
        let mut calls = 0;
        assert!(
            reader
                .read_spans(&ranges, 4096, &mut staging, |_, _| {
                    calls += 1;
                    Ok(())
                })
                .is_err()
        );
        assert_eq!(calls, 0);
    }
    let end = plan_spans(&[(u64::MAX - 1, 1)], 4096, u64::MAX, 4096)?;
    assert_eq!((end[0].begin, end[0].end), (u64::MAX - 4095, u64::MAX));
    Ok(())
}

#[test]
fn range_spans_preserve_destination_bytes() -> Result<()> {
    let dir = temp_dir("span-destinations")?;
    for (name, salt) in [("a", 17), ("b", 83)] {
        let bytes: Vec<_> = (0..32789).map(|i| ((i + salt) % 251) as u8).collect();
        std::fs::write(dir.path().join(name), bytes)?;
    }
    for direct in [false, true] {
        for (case, requests) in [
            vec![("a", 17, 8311, 64), ("a", 8328, 4093, 9000)],
            vec![("a", 31, 37, 128), ("a", 33, 11, 64), ("a", 61, 7, 256)],
            vec![("a", 32760, 29, 64), ("a", 7, 23, 256), ("a", 7, 23, 512)],
            vec![("b", 3, 4111, 512), ("a", 123, 71, 64), ("a", 151, 23, 80)],
        ]
        .into_iter()
        .enumerate()
        {
            let shards = ["a", "b"]
                .into_iter()
                .filter(|name| requests.iter().any(|r| r.0 == *name))
                .map(|name| {
                    Ok((
                        name.to_owned(),
                        SpanReader::open(&dir.path().join(name), direct)?,
                    ))
                })
                .collect::<Result<BTreeMap<_, _>>>()?;
            let reader = DiskReader::detached(shards);
            let ranges: Vec<_> = requests
                .iter()
                .map(|&(name, offset, len, destination)| {
                    (
                        destination,
                        NativeRange {
                            shard: name.into(),
                            offset,
                            len,
                        },
                    )
                })
                .collect();
            let counts = compare_range_reads(&reader, &ranges, 16384, 8192, 32)?;
            if !direct && case == 0 {
                assert_eq!(counts, (2, 0));
            }
            if !direct && case == 1 {
                assert_eq!(counts, (0, 1));
            }
            let invalid = NativeRange {
                shard: "a".into(),
                offset: 32788,
                len: 2,
            };
            assert!(
                reader
                    .read_parts(&[(0, &invalid)], &mut [0; 32], 8192)
                    .is_err()
            );
            assert!(
                reader
                    .read_parts(&[(32, &ranges[0].1)], &mut [0; 32], 8192)
                    .is_err()
            );
            assert!(
                reader
                    .read_parts(&[(0, &ranges[0].1)], &mut [0; 16384], 0)
                    .is_err()
            );
        }
    }
    let reader = DiskReader::detached(
        [(
            "a".to_owned(),
            SpanReader::open(&dir.path().join("a"), false)?,
        )]
        .into(),
    );
    OpenOptions::new()
        .write(true)
        .open(dir.path().join("a"))?
        .set_len(3)?;
    let native = NativeRange {
        shard: "a".into(),
        offset: 17,
        len: 8311,
    };
    assert!(
        reader
            .read_parts(&[(64, &native)], &mut vec![0; 16384], 8192)
            .is_err()
    );
    assert!(reader.staging.take().is_none());
    Ok(())
}

#[test]
#[ignore = "CPU production-size native range identity and staging capacity"]
fn production_text_ranges_preserve_bytes_without_staging() -> Result<()> {
    use std::io::Write;
    let dir = temp_dir("text-spans")?;
    let mut file = File::create(dir.path().join("text"))?;
    let lengths = [
        262144000u64,
        262144000,
        262144000,
        10485760,
        83886080,
        83886080,
        10485760,
    ];
    let extent = 17 + lengths.iter().sum::<u64>();
    let mut at = 0;
    while at < extent {
        let n = (1024 * 1024).min((extent - at) as usize);
        let bytes: Vec<_> = (0..n).map(|i| ((at + i as u64) % 251) as u8).collect();
        file.write_all(&bytes)?;
        at += n as u64;
    }
    drop(file);
    let reader = DiskReader::detached(
        [(
            "text".to_owned(),
            SpanReader::open(&dir.path().join("text"), false)?,
        )]
        .into(),
    );
    let mut offset = 17;
    let mut destination = 64;
    let ranges: Vec<_> = lengths
        .into_iter()
        .map(|len| {
            let pair = (
                destination,
                NativeRange {
                    shard: "text".into(),
                    offset,
                    len,
                },
            );
            offset += len;
            destination += len;
            pair
        })
        .collect();
    assert_eq!(lengths.iter().sum::<u64>(), 975175680);
    assert_eq!(
        lengths
            .iter()
            .map(|n| n.div_ceil(32 * 1024 * 1024))
            .sum::<u64>(),
        32
    );
    assert_eq!(
        compare_range_reads(
            &reader,
            &ranges,
            destination as usize + 10240 + 64,
            32 * 1024 * 1024,
            10240
        )?,
        (7, 0)
    );
    Ok(())
}

#[test]
fn a_truncated_shard_names_the_range() -> Result<()> {
    let dir = temp_dir("truncated")?;
    std::fs::write(dir.path().join("shard-0.safetensors"), vec![0u8; 1000])?;
    let catalogue = ExpertCatalogue::from_manifest(
        &manifest("shard-0.safetensors", "shard-0.safetensors"),
        geometry(),
        crate::model_spec::ExpertFormat::Bf16,
    )?;
    let Err(error) = DiskReader::open(&catalogue, dir.path(), 1) else {
        panic!("open succeeded on a truncated shard");
    };
    let error = error.to_string();
    assert!(error.contains("exceeds 1000 bytes"), "{error}");
    Ok(())
}

#[test]
fn ring_slots_are_guarded_until_their_lease_drops() -> Result<()> {
    let (dir, catalogue) = staged("shard-0.safetensors", "shard-0.safetensors")?;
    let reader = DiskReader::open(&catalogue, dir.path(), 2)?;
    let first = reader.read_expert(0, 0, &catalogue, catalogue.slot_bytes())?;
    let second = reader.read_expert(0, 1, &catalogue, catalogue.slot_bytes())?;
    assert_ne!(first, second);
    let error = reader
        .read_expert(0, 2, &catalogue, catalogue.slot_bytes())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("all 2 disk ring slots are in use"),
        "{error}"
    );
    drop(reader.values(first)?);
    assert!(reader.values(first).is_err());
    let third = reader.read_expert(0, 2, &catalogue, catalogue.slot_bytes())?;
    assert_eq!(third, first);
    Ok(())
}

#[test]
fn a_slot_can_be_filled_while_another_is_read() -> Result<()> {
    let (dir, catalogue) = staged("shard-0.safetensors", "shard-0.safetensors")?;
    let reader = DiskReader::open(&catalogue, dir.path(), 2)?;
    let first = reader.read_expert(0, 0, &catalogue, catalogue.slot_bytes())?;
    let values = reader.values(first)?;
    let second = reader.read_expert(0, 1, &catalogue, catalogue.slot_bytes())?;
    assert_ne!(first, second);
    let second_values = reader.values(second)?;
    assert_eq!(values.len(), 96);
    assert_eq!(second_values.len(), 96);
    assert_ne!(values[0].to_bits(), second_values[0].to_bits());
    drop(values);
    drop(second_values);
    assert!(reader.values(first).is_err());
    let single = DiskReader::open(&catalogue, dir.path(), 1)?;
    let held = single.read_expert(0, 0, &catalogue, catalogue.slot_bytes())?;
    let error = single
        .read_expert(0, 1, &catalogue, catalogue.slot_bytes())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("all 1 disk ring slots are in use"),
        "{error}"
    );
    drop(single.values(held)?);
    Ok(())
}

#[test]
fn a_copied_slot_returns_only_through_its_copy_event() -> Result<()> {
    let (dir, catalogue) = staged("shard-0.safetensors", "shard-0.safetensors")?;
    let reader = DiskReader::open(&catalogue, dir.path(), 1)?;
    let slot = reader.read_expert(0, 0, &catalogue, catalogue.slot_bytes())?;
    reader.values(slot)?.copied(5)?;
    let error = reader
        .read_expert(0, 1, &catalogue, catalogue.slot_bytes())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("all 1 disk ring slots are in use"),
        "{error}"
    );
    let error = reader.reclaim(slot, 4).unwrap_err().to_string();
    assert!(error.contains("has no copy with event 4"), "{error}");
    reader.reclaim(slot, 5)?;
    let again = reader.read_expert(0, 1, &catalogue, catalogue.slot_bytes())?;
    assert_eq!(again, slot);
    Ok(())
}

fn native_workers(tag: &str) -> Result<(TempDir, std::sync::Arc<ExpertCatalogue>)> {
    use std::sync::Arc;
    let dir = temp_dir(tag)?;
    let geometry = ExpertGeometry {
        intermediate: 8,
        ..geometry()
    };
    let mut bytes = Vec::new();
    let mut manifest = TensorManifest {
        entries: BTreeMap::new(),
        resident_bytes: 0,
    };
    for layer in 0..geometry.layers {
        for (role, dims) in [
            ("gate_up_proj", vec![4, 16, 8]),
            ("down_proj", vec![4, 8, 8]),
        ] {
            let start = bytes.len() as u64;
            for index in 0..dims.iter().product::<usize>() {
                let value =
                    bf16::from_f32(((index * 37 + layer as usize * 11) % 53) as f32 / 64.0 - 0.4);
                bytes.extend(value.to_bits().to_le_bytes());
            }
            manifest.entries.insert(
                format!("model.language_model.layers.{layer}.mlp.experts.{role}"),
                entry(role, dims, "native.bin", start, bytes.len() as u64 - start),
            );
        }
    }
    std::fs::write(dir.path().join("native.bin"), bytes)?;
    let catalogue = Arc::new(ExpertCatalogue::from_manifest(
        &manifest,
        geometry,
        crate::model_spec::ExpertFormat::Bf16,
    )?);
    Ok((dir, catalogue))
}

#[test]
fn disk_workers_preserve_compacted_rows_choices_and_native_offsets() -> Result<()> {
    use crate::cpu::expert_ffn::{Contribution, Isa, Scratch, Shape, contribution};
    use crate::experts::runtime::Route;
    let (dir, catalogue) = native_workers("workers")?;
    let shape = Shape::new(8, 8)?;
    let mut pool = DiskExperts::new(catalogue.clone(), dir.path(), 2, 3)?;
    let oracle = DiskReader::open(&catalogue, dir.path(), 1)?;
    let mut scratch = Scratch::new(&shape);
    let hidden = (0..24)
        .map(|index| bf16::from_f32(((index * 11) % 29) as f32 / 32.0))
        .collect::<Vec<_>>();
    for (layer, form) in [
        (1, crate::cpu::expert_ffn::Form::Lane8),
        (0, crate::cpu::expert_ffn::Form::Lane16),
        (1, crate::cpu::expert_ffn::Form::Lane8),
    ] {
        let routes = [
            Route {
                row: 1,
                choice: 5,
                expert: 3,
                weight: bf16::from_f32(0.25).to_f32(),
            },
            Route {
                row: 0,
                choice: 1,
                expert: 0,
                weight: bf16::from_f32(0.5).to_f32(),
            },
            Route {
                row: 2,
                choice: 4,
                expert: 3,
                weight: bf16::from_f32(0.75).to_f32(),
            },
        ];
        let mut output = vec![bf16::from_f32(-99.0); 6 * 8];
        let mut expected = output.clone();
        for route in routes {
            let slot =
                oracle.read_expert(layer, route.expert, &catalogue, catalogue.slot_bytes())?;
            let values = oracle.values(slot)?;
            let first = route.row as usize * 8;
            contribution(
                Isa::detect(),
                Contribution {
                    form,
                    shape: &shape,
                    arena: &values,
                    weights: &crate::cpu::expert_ffn::ExpertWeights::from_slot(
                        shape,
                        0..values.len(),
                        catalogue.layout(),
                    )?,
                    hidden: &hidden[first..first + 8],
                    routing: route.weight,
                    rounding: crate::model_spec::SwigluRounding::Twice,
                    limit: 0.0,
                    routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
                },
                &mut expected[route.choice as usize * 8..(route.choice as usize + 1) * 8],
                &mut scratch,
            )?;
        }
        assert!(
            pool.start(Job {
                layer,
                hidden: &hidden,
                rows: 3,
                routes: &[routes[0], routes[0]],
                form
            })
            .is_err()
        );
        pool.start(Job {
            layer,
            hidden: &hidden,
            rows: 3,
            routes: &routes,
            form,
        })?;
        assert!(
            pool.start(Job {
                layer,
                hidden: &hidden,
                rows: 3,
                routes: &routes,
                form
            })
            .is_err()
        );
        pool.finish(&mut output)?;
        assert_eq!(output, expected);
        assert!(pool.finish(&mut output).is_err());
    }
    Ok(())
}

#[test]
fn disk_scoped_host_errors_drain_jobs_and_preserve_both_failures() -> Result<()> {
    use crate::experts::runtime::Route;
    let (dir, catalogue) = native_workers("scoped-errors")?;
    let mut pool = DiskExperts::new(catalogue, dir.path(), 2, 1)?;
    let hidden = [bf16::from_f32(0.25); 8];
    let routes = [0, 1].map(|expert| Route {
        row: 0,
        choice: expert,
        expert,
        weight: bf16::from_f32(0.5).to_f32(),
    });
    let mut expected = vec![bf16::ZERO; 16];
    pool.run(
        Job {
            layer: 0,
            hidden: &hidden,
            rows: 1,
            routes: &routes,
            form: crate::cpu::expert_ffn::Form::Lane8,
        },
        &mut expected,
        |_| Ok(()),
    )?;
    assert!(expected.iter().all(|value| value.to_f32().is_finite()));
    assert!(expected.iter().any(|&value| value != bf16::ZERO));
    for fault in ["ready_weights", "pool.run"] {
        let mut output = vec![bf16::from_f32(-99.0); 16];
        let error = pool
            .run(
                Job {
                    layer: 0,
                    hidden: &hidden,
                    rows: 1,
                    routes: &routes,
                    form: crate::cpu::expert_ffn::Form::Lane8,
                },
                &mut output,
                |_| bail!("{fault}"),
            )
            .expect_err("host error must be returned");
        assert!(format!("{error:#}").contains(fault));
        assert!(!pool.running);
        pool.check_ready()?;
        assert!(pool.workers.iter().all(|worker| worker.work.is_some()));
        assert!(output.iter().all(|&value| value == bf16::from_f32(-99.0)));
        pool.run(
            Job {
                layer: 0,
                hidden: &hidden,
                rows: 1,
                routes: &routes,
                form: crate::cpu::expert_ffn::Form::Lane8,
            },
            &mut output,
            |_| Ok(()),
        )?;
        assert_eq!(output, expected);
    }
    let path = dir.path().join("native.bin");
    let native = std::fs::read(&path)?;
    std::fs::write(&path, [])?;
    let mut output = vec![bf16::ZERO; 16];
    let error = pool
        .run(
            Job {
                layer: 0,
                hidden: &hidden,
                rows: 1,
                routes: &routes,
                form: crate::cpu::expert_ffn::Form::Lane8,
            },
            &mut output,
            |_| bail!("host failure"),
        )
        .expect_err("host and disk errors must both be returned");
    let error = format!("{error:#}");
    assert!(
        error.contains("host failure") && error.contains("disk worker"),
        "{error}"
    );
    assert!(!pool.running);
    assert!(pool.workers.iter().all(|worker| worker.work.is_some()));
    std::fs::write(&path, native)?;
    pool.run(
        Job {
            layer: 0,
            hidden: &hidden,
            rows: 1,
            routes: &routes,
            form: crate::cpu::expert_ffn::Form::Lane8,
        },
        &mut output,
        |_| Ok(()),
    )?;
    assert_eq!(output, expected);
    Ok(())
}

#[test]
fn disk_partial_start_drains_accepted_work() -> Result<()> {
    let (dir, catalogue) = native_workers("partial-start")?;
    let mut pool = DiskExperts::new(catalogue, dir.path(), 2, 1)?;
    let stopped = &mut pool.workers[1];
    stopped.input.take();
    stopped.handle.take().unwrap().join().unwrap();
    let (input, receiver) = std::sync::mpsc::sync_channel(1);
    drop(receiver);
    stopped.input = Some(input);
    assert!(
        pool.start(Job {
            layer: 0,
            hidden: &[bf16::ZERO; 8],
            rows: 1,
            routes: &[],
            form: crate::cpu::expert_ffn::Form::Lane8
        })
        .is_err()
    );
    assert!(!pool.running);
    assert!(pool.failed);
    assert!(pool.check_ready().is_err());
    assert!(pool.workers.iter().all(|worker| worker.work.is_some()));
    assert!(
        pool.start(Job {
            layer: 0,
            hidden: &[bf16::ZERO; 8],
            rows: 1,
            routes: &[],
            form: crate::cpu::expert_ffn::Form::Lane8
        })
        .is_err()
    );
    Ok(())
}

#[test]
fn disk_partial_finish_drains_other_workers() -> Result<()> {
    let (dir, catalogue) = native_workers("partial-finish")?;
    let mut pool = DiskExperts::new(catalogue, dir.path(), 2, 1)?;
    pool.start(Job {
        layer: 0,
        hidden: &[bf16::ZERO; 8],
        rows: 1,
        routes: &[],
        form: crate::cpu::expert_ffn::Form::Lane8,
    })?;
    let (sender, output) = std::sync::mpsc::sync_channel(1);
    drop(sender);
    drop(std::mem::replace(&mut pool.workers[0].output, output));
    assert!(pool.finish(&mut []).is_err());
    assert!(!pool.running);
    assert!(pool.failed);
    assert!(pool.check_ready().is_err());
    assert!(pool.workers[1].work.is_some());
    assert!(
        pool.start(Job {
            layer: 0,
            hidden: &[bf16::ZERO; 8],
            rows: 1,
            routes: &[],
            form: crate::cpu::expert_ffn::Form::Lane8
        })
        .is_err()
    );
    Ok(())
}

#[test]
fn disk_short_output_drains_jobs_before_reuse() -> Result<()> {
    use crate::experts::runtime::Route;
    let (dir, catalogue) = native_workers("short-output")?;
    let mut pool = DiskExperts::new(catalogue, dir.path(), 2, 1)?;
    let hidden = [bf16::from_f32(0.25); 8];
    let routes = [0, 1].map(|expert| Route {
        row: 0,
        choice: expert,
        expert,
        weight: bf16::from_f32(0.5).to_f32(),
    });
    pool.start(Job {
        layer: 0,
        hidden: &hidden,
        rows: 1,
        routes: &routes,
        form: crate::cpu::expert_ffn::Form::Lane8,
    })?;
    assert!(pool.finish(&mut []).is_err());
    assert!(!pool.running);
    pool.check_ready()?;
    assert!(pool.workers.iter().all(|worker| worker.work.is_some()));
    let mut output = [bf16::ZERO; 16];
    pool.start(Job {
        layer: 0,
        hidden: &hidden,
        rows: 1,
        routes: &routes,
        form: crate::cpu::expert_ffn::Form::Lane8,
    })?;
    pool.finish(&mut output)?;
    assert!(output.iter().any(|&value| value != bf16::ZERO));
    Ok(())
}

#[test]
fn fp8_disk_workers_preserve_native_scales_rows_and_choices() -> Result<()> {
    use crate::cpu::expert_ffn::{
        Fp8Contribution, Isa, Scratch, Shape, fp8_contribution, native_bytes,
    };
    use crate::experts::runtime::Route;
    use std::sync::Arc;
    let dir = temp_dir("fp8-workers")?;
    let alignment = filesystem_alignment(&File::open(dir.path())?)?;
    let geometry = ExpertGeometry {
        hidden: u32::try_from(alignment / 32)?,
        intermediate: 32,
        ..geometry()
    };
    let manifest = fp8_manifest(geometry);
    let len = manifest
        .entries
        .values()
        .map(|e| e.data_offsets[1])
        .max()
        .context("empty fixture")?;
    let mut bytes = vec![0u8; len as usize];
    for (name, entry) in &manifest.entries {
        let data = &mut bytes[entry.data_offsets[0] as usize..entry.data_offsets[1] as usize];
        if name.ends_with("weight_scale") {
            for (index, value) in data.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let scale = bf16::from_f32(
                    (1.0 + ((index + entry.data_offsets[0] as usize / 2) % 17) as f32 / 16.0) / 8.0,
                );
                value.copy_from_slice(&scale.to_le_bytes());
            }
        } else {
            for (index, value) in data.iter_mut().enumerate() {
                *value = (((index * 37 + entry.data_offsets[0] as usize) % 64) as u8)
                    | (((index / 7 % 2) as u8) << 7);
            }
        }
    }
    std::fs::write(dir.path().join("fp8-0.safetensors"), bytes)?;
    let catalogue = Arc::new(ExpertCatalogue::from_manifest(
        &manifest,
        geometry,
        crate::model_spec::ExpertFormat::Fp8W8a16,
    )?);
    let mut pool = DiskExperts::new(catalogue.clone(), dir.path(), 2, 3)?;
    let reader = DiskReader::open(&catalogue, dir.path(), 1)?;
    let direct = DiskReader::open(&catalogue, dir.path(), 1)?;
    let shape = Shape::new(geometry.hidden as usize, geometry.intermediate as usize)?;
    let native = crate::cpu::expert_ffn::ExpertWeights::from_slot(
        shape,
        0..usize::try_from(catalogue.slot_bytes() / 2)?,
        catalogue.layout(),
    )?;
    let layout = catalogue.layout().fp8_slot().context("FP8 fixture slot")?;
    let mut swapped = layout.clone();
    std::mem::swap(&mut swapped.gate_scale, &mut swapped.up_scale);
    let mut scratch = Scratch::new(&shape);
    let hidden = (0..3 * shape.hidden)
        .map(|k| bf16::from_f32(((k * 11 % 29) as f32 - 13.0) / 32.0))
        .collect::<Vec<_>>();
    for (layer, form) in [
        (1, crate::cpu::expert_ffn::Form::Lane8),
        (0, crate::cpu::expert_ffn::Form::Lane16),
        (1, crate::cpu::expert_ffn::Form::Lane8),
    ] {
        let routes = [(1, 5, 3, 0.25), (0, 1, 0, 0.5), (2, 4, 3, 0.75)].map(
            |(row, choice, expert, weight)| Route {
                row,
                choice,
                expert,
                weight: bf16::from_f32(weight).to_f32(),
            },
        );
        let mut actual = vec![bf16::from_f32(-99.0); 6 * shape.hidden];
        let mut expected = actual.clone();
        let mut shifted = actual.clone();
        for route in routes {
            let slot =
                reader.read_expert(layer, route.expert, &catalogue, catalogue.slot_bytes())?;
            let values = reader.values(slot)?;
            for (layout, result) in [(layout, &mut expected), (&swapped, &mut shifted)] {
                fp8_contribution(
                    Isa::Scalar,
                    Fp8Contribution {
                        form,
                        shape: &shape,
                        slot: native_bytes(&values),
                        slot_layout: layout,
                        hidden: &hidden[route.row as usize * shape.hidden..][..shape.hidden],
                        routing: route.weight,
                        rounding: crate::model_spec::SwigluRounding::Twice,
                        limit: 0.0,
                        routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
                    },
                    &mut result[route.choice as usize * shape.hidden..][..shape.hidden],
                    &mut scratch,
                )?;
            }
        }
        assert_ne!(expected, shifted);
        let mut work = Work {
            layer,
            hidden: hidden.clone(),
            routes: routes.to_vec(),
            form,
            output: actual.clone(),
            swiglu_rounding: crate::model_spec::SwigluRounding::Twice,
            swiglu_limit: 0.0,
            routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
        };
        disk_contributions::<true>(
            &direct,
            &catalogue,
            &mut work,
            &native,
            &mut scratch,
            &mut vec![bf16::ZERO; shape.hidden],
            Isa::Scalar,
        )?;
        assert_eq!(work.output, expected);
        // SAFETY: these single-slot readers have completed all work and hold no lease.
        unsafe {
            let borrowed = &*direct.ring[0].packed_view.get();
            let packed = &*reader.ring[0].packed_view.get();
            let residues = &*direct.ring[0].residues.get();
            assert_eq!(borrowed.capacity(), 0);
            assert!(packed.capacity() >= catalogue.slot_bytes() as usize);
            assert!(residues.iter().any(|&r| r != 0));
        }
        pool.start(Job {
            layer,
            hidden: &hidden,
            rows: 3,
            routes: &routes,
            form,
        })?;
        pool.finish(&mut actual)?;
        assert_eq!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
    println!(
        "PASS FP8_DISK_POOL layers=2 jobs=3 rows=3 choices=3 native_offsets=true bit_mismatches=0"
    );
    Ok(())
}

#[test]
fn fp8_slot_packs_the_six_ranges_in_the_documented_order() -> Result<()> {
    let geometry = geometry();
    let dir = temp_dir("fp8-order")?;
    let manifest = fp8_manifest(geometry);
    let mut bytes = 0u64;
    for entry in manifest.entries.values() {
        bytes = bytes.max(entry.data_offsets[1]);
    }
    std::fs::write(
        dir.path().join("fp8-0.safetensors"),
        pattern(bytes as usize, 5),
    )?;
    let catalogue = ExpertCatalogue::from_manifest(
        &manifest,
        geometry,
        crate::model_spec::ExpertFormat::Fp8W8a16,
    )?;
    assert_eq!(catalogue.slot_bytes(), 128);
    let reader = DiskReader::open(&catalogue, dir.path(), 1)?;
    let slot = reader.read_expert(1, 2, &catalogue, catalogue.slot_bytes())?;
    let ExpertRange::Fp8 {
        gate,
        up,
        down,
        gate_scale,
        up_scale,
        down_scale,
    } = catalogue.range(1, 2)?
    else {
        bail!("FP8 range expected");
    };
    let file = std::fs::File::open(dir.path().join("fp8-0.safetensors"))?;
    let mut expected = Vec::new();
    for native in [gate, up, down, gate_scale, up_scale, down_scale] {
        let mut raw = vec![0u8; native.len as usize];
        file.read_exact_at(&mut raw, native.offset)?;
        expected.extend_from_slice(&raw);
    }
    assert_eq!(expected.len(), catalogue.slot_bytes() as usize);
    let expected: Vec<bf16> = expected
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| bf16::from_bits(u16::from_le_bytes(*pair)))
        .collect();
    assert_eq!(reader.values(slot)?.to_vec(), expected);
    Ok(())
}

#[test]
#[ignore = "CPU-only real checkpoint; set FF_MODEL"]
fn reads_the_published_checkpoint_ranges() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let model = crate::model_spec::ModelSpec::read(&dir)?;
    let geometry = ExpertGeometry::from_model(&model)?;
    let mapped = crate::checkpoint::MappedCheckpoint::open(&dir)?;
    let manifest = mapped.manifest(&model, crate::checkpoint::LoadPolicy::TextOnly)?;
    let catalogue =
        ExpertCatalogue::from_manifest(&manifest, geometry, crate::model_spec::ExpertFormat::Bf16)?;
    let reader = DiskReader::open(&catalogue, &dir, 2)?;
    let gate_up_elements = 2 * geometry.intermediate as usize * geometry.hidden as usize;
    let down_elements = geometry.hidden as usize * geometry.intermediate as usize;
    for (layer, expert) in [(0u32, 0u32), (39, 255)] {
        let slot = reader.read_expert(layer, expert, &catalogue, catalogue.slot_bytes())?;
        let values = reader.values(slot)?.to_vec();
        let ExpertRange::Bf16 { gate_up, down } = catalogue.range(layer, expert)? else {
            bail!("BF16 range expected");
        };
        for (name, range, offset, elements) in [
            (
                format!("model.language_model.layers.{layer}.mlp.experts.gate_up_proj"),
                gate_up,
                0usize,
                gate_up_elements,
            ),
            (
                format!("model.language_model.layers.{layer}.mlp.experts.down_proj"),
                down,
                gate_up_elements,
                down_elements,
            ),
        ] {
            let file = std::fs::File::open(dir.join(range.shard.as_ref()))?;
            let map = unsafe { memmap2::MmapOptions::new().map(&file)? };
            let tensors = safetensors::SafeTensors::deserialize(&map)?;
            let data = tensors.tensor(&name)?.data();
            let start = expert as usize * elements * 2;
            for index in 0..elements {
                let value = values[offset + index].to_bits();
                let expected =
                    u16::from_le_bytes([data[start + index * 2], data[start + index * 2 + 1]]);
                assert_eq!(value, expected, "{name} element {index}");
            }
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn smaps_vma_fields(addr: usize) -> Result<(usize, String)> {
    let smaps = std::fs::read_to_string("/proc/self/smaps")?;
    let mut in_vma = false;
    let mut anon_huge_kb = 0usize;
    let mut vm_flags = String::new();
    for line in smaps.lines() {
        if let Some((range, _)) = line.split_once(' ')
            && let Some((lo, hi)) = range.split_once('-')
            && let (Ok(lo), Ok(hi)) = (usize::from_str_radix(lo, 16), usize::from_str_radix(hi, 16))
        {
            if in_vma {
                break;
            }
            in_vma = addr >= lo && addr < hi;
            continue;
        }
        if !in_vma {
            continue;
        }
        if let Some(rest) = line.strip_prefix("AnonHugePages:")
            && let Some(kb) = rest.split_whitespace().next()
        {
            anon_huge_kb = kb.parse()?;
        } else if let Some(rest) = line.strip_prefix("VmFlags:") {
            vm_flags = rest.trim().to_string();
        }
    }
    Ok((anon_huge_kb, vm_flags))
}

#[cfg(target_os = "linux")]
#[test]
fn aligned_bytes_new_huge_is_2m_aligned() -> Result<()> {
    let bytes = 4 << 20;
    let mut buf = AlignedBytes::new_huge(bytes, 4096)?;
    let addr = buf.as_ptr() as usize;
    assert_eq!(buf.len(), bytes);
    assert_eq!(buf.alignment(), 2 << 20);
    assert_eq!(
        addr % (2 << 20),
        0,
        "address {addr:#x} is not 2 MiB-aligned"
    );
    // Write before reading so first faults populate writable pages on the 2 MiB-aligned mapping.
    for (i, byte) in buf.as_mut().iter_mut().enumerate() {
        *byte = ((i * 131 + 17) & 0xff) as u8;
    }
    assert_eq!(buf.as_mut()[0], 17);
    assert_eq!(
        buf.as_mut()[bytes - 1],
        (((bytes - 1) * 131 + 17) & 0xff) as u8
    );
    let (_, vm_flags) = smaps_vma_fields(addr)?;
    assert!(
        vm_flags.split_whitespace().any(|flag| flag == "hg"),
        "MADV_HUGEPAGE flag `hg` missing from VmFlags: {vm_flags:?}"
    );
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires host THP allocation"]
fn aligned_bytes_new_huge_is_backed_by_thp() -> Result<()> {
    let bytes = 4 << 20;
    let mut buf = AlignedBytes::new_huge(bytes, 4096)?;
    let addr = buf.as_ptr() as usize;
    // Write before reading so first faults allocate 2 MiB THP folios rather than the shared 4 KiB zero page.
    for (i, byte) in buf.as_mut().iter_mut().enumerate() {
        *byte = ((i * 131 + 17) & 0xff) as u8;
    }
    let enabled =
        std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled").unwrap_or_default();
    let (anon_huge_kb, _) = smaps_vma_fields(addr)?;
    assert_eq!(
        anon_huge_kb,
        bytes / 1024,
        "expected full 4096 kB THP backing, got {anon_huge_kb} kB (enabled={enabled:?})"
    );
    Ok(())
}
