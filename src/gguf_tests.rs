use super::*;
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

fn put_u32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
}

fn put_u64(b: &mut Vec<u8>, v: u64) {
    b.extend_from_slice(&v.to_le_bytes());
}

fn put_str(b: &mut Vec<u8>, s: &str) {
    put_u64(b, s.len() as u64);
    b.extend_from_slice(s.as_bytes());
}

fn synthetic() -> Vec<u8> {
    let mut b = Vec::new();
    put_u32(&mut b, MAGIC);
    put_u32(&mut b, 3);
    put_u64(&mut b, 2);
    put_u64(&mut b, 2);
    put_str(&mut b, "general.alignment");
    put_u32(&mut b, 4);
    put_u32(&mut b, 32);
    put_str(&mut b, "general.architecture");
    put_u32(&mut b, 8);
    put_str(&mut b, "test");
    put_str(&mut b, "f32.tensor");
    put_u32(&mut b, 2);
    put_u64(&mut b, 4);
    put_u64(&mut b, 8);
    put_u32(&mut b, 0);
    put_u64(&mut b, 0);
    put_str(&mut b, "q4.tensor");
    put_u32(&mut b, 2);
    put_u64(&mut b, 32);
    put_u64(&mut b, 2);
    put_u32(&mut b, 2);
    put_u64(&mut b, 128);
    while b.len() % 32 != 0 {
        b.push(0);
    }
    b.extend_from_slice(&[0xAB; 128]);
    b.extend_from_slice(&[0xCD; 36]);
    b
}

struct TempGguf(PathBuf);

impl TempGguf {
    fn new(bytes: &[u8]) -> Result<Self> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "flyingfish-gguf-reader-{}-{}.gguf",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::write(&path, bytes)?;
        Ok(Self(path))
    }
}

impl Drop for TempGguf {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[test]
fn synthetic_container_parses() -> Result<()> {
    let bytes = synthetic();
    let parsed = parse(&bytes)?;
    let header = &parsed.header;
    let tensors = &parsed.tensors;
    ensure!(header.version == 3, "version {}", header.version);
    ensure!(
        header.tensor_count == 2,
        "tensor_count {}",
        header.tensor_count
    );
    ensure!(header.alignment == 32, "alignment {}", header.alignment);
    ensure!(
        header.architecture.as_deref() == Some("test"),
        "architecture {:?}",
        header.architecture
    );
    ensure!(tensors.len() == 2, "tensors {}", tensors.len());

    let f32t = tensors
        .iter()
        .find(|t| t.name == "f32.tensor")
        .context("f32.tensor missing")?;
    ensure!(
        f32t.ggml_type == GgmlType::F32,
        "f32 type {:?}",
        f32t.ggml_type
    );
    ensure!(f32t.dims == [4, 8], "f32 dims {:?}", f32t.dims);
    ensure!(f32t.offset == 0, "f32 offset {}", f32t.offset);
    ensure!(f32t.nbytes == 128, "f32 nbytes {}", f32t.nbytes);

    let q4 = tensors
        .iter()
        .find(|t| t.name == "q4.tensor")
        .context("q4.tensor missing")?;
    ensure!(q4.ggml_type == GgmlType::Q4_0, "q4 type {:?}", q4.ggml_type);
    ensure!(q4.dims == [32, 2], "q4 dims {:?}", q4.dims);
    ensure!(q4.offset == 128, "q4 offset {}", q4.offset);
    ensure!(q4.nbytes == 36, "q4 nbytes {}", q4.nbytes);
    Ok(())
}

#[test]
fn opens_a_file_from_disk() -> Result<()> {
    let tmp = TempGguf::new(&synthetic())?;
    let file = GgufFile::open(&tmp.0)?;
    let header = file.header();
    ensure!(header.version == 3, "version {}", header.version);
    ensure!(
        header.tensor_count == 2,
        "tensor_count {}",
        header.tensor_count
    );
    ensure!(header.alignment == 32, "alignment {}", header.alignment);
    ensure!(
        header.architecture.as_deref() == Some("test"),
        "architecture {:?}",
        header.architecture
    );
    ensure!(
        file.tensor("f32.tensor").is_some_and(|t| t.nbytes == 128),
        "f32.tensor missing or wrong size"
    );
    ensure!(
        file.tensor("q4.tensor").is_some_and(|t| t.nbytes == 36),
        "q4.tensor missing or wrong size"
    );
    ensure!(file.tensors().count() == 2, "tensor iterator count");
    Ok(())
}

#[test]
fn bad_magic_is_rejected() {
    let mut bytes = synthetic();
    bytes[0] = b'X';
    assert!(parse(&bytes).is_err(), "accepted a bad magic");
}

#[test]
fn truncated_file_is_rejected() {
    let bytes = synthetic();
    let cut = bytes.len() / 2;
    assert!(parse(&bytes[..cut]).is_err(), "accepted a truncated file");
}

#[test]
fn tensor_count_beyond_index_bytes_is_rejected() {
    let mut bytes = Vec::new();
    put_u32(&mut bytes, MAGIC);
    put_u32(&mut bytes, 3);
    put_u64(&mut bytes, 64);
    put_u64(&mut bytes, 0);
    bytes.resize(96, 0);
    assert!(
        parse(&bytes).is_err(),
        "accepted a tensor count beyond the index bytes"
    );
}

#[test]
fn metadata_array_length_beyond_file_is_rejected() {
    let mut bytes = Vec::new();
    put_u32(&mut bytes, MAGIC);
    put_u32(&mut bytes, 3);
    put_u64(&mut bytes, 0);
    put_u64(&mut bytes, 1);
    put_str(&mut bytes, "arr");
    put_u32(&mut bytes, 9);
    put_u32(&mut bytes, 5);
    put_u64(&mut bytes, 1 << 40);
    assert!(
        parse(&bytes).is_err(),
        "accepted a metadata array length beyond the file"
    );
}

#[test]
fn deeply_nested_metadata_array_is_rejected() {
    let nested = |levels: usize| {
        let mut bytes = Vec::new();
        put_u32(&mut bytes, MAGIC);
        put_u32(&mut bytes, 3);
        put_u64(&mut bytes, 0);
        put_u64(&mut bytes, 1);
        put_str(&mut bytes, "nested");
        put_u32(&mut bytes, 9);
        for _ in 0..levels {
            put_u32(&mut bytes, 9);
            put_u64(&mut bytes, 1);
        }
        put_u32(&mut bytes, 4);
        put_u64(&mut bytes, 0);
        bytes.resize(512, 0);
        bytes
    };
    assert!(
        parse(&nested(MAX_META_NESTING as usize + 1)).is_err(),
        "accepted metadata nested deeper than the limit"
    );
    assert!(
        parse(&nested(MAX_META_NESTING as usize)).is_ok(),
        "rejected metadata nested exactly at the limit"
    );
}

#[test]
fn tensor_nbytes_rejects_overflow_empty_zero_and_misaligned_ne0() -> Result<()> {
    assert!(tensor_nbytes("empty", GgmlType::F32, &[]).is_err());
    assert!(tensor_nbytes("zero", GgmlType::F32, &[32, 0]).is_err());
    assert!(tensor_nbytes("misaligned_q4", GgmlType::Q4_0, &[16, 2]).is_err());
    assert!(tensor_nbytes("overflow", GgmlType::F32, &[1u64 << 63, 1u64 << 63]).is_err());
    assert_eq!(tensor_nbytes("ok_q4", GgmlType::Q4_0, &[32, 2])?, 36);
    Ok(())
}

#[test]
fn oversized_tensor_name_is_rejected_before_slice_read() {
    let mut bytes = Vec::new();
    put_u32(&mut bytes, MAGIC);
    put_u32(&mut bytes, 3);
    put_u64(&mut bytes, 1);
    put_u64(&mut bytes, 0);
    put_u64(&mut bytes, 1 << 30);
    bytes.resize(128, 0);
    let err = parse(&bytes)
        .err()
        .expect("oversized name accepted")
        .to_string();
    assert!(err.contains("over the 64-byte limit"), "{err}");
}

#[test]
fn metadata_strict_validation_rejects_duplicates_wrong_types_and_bad_arrays() {
    let make = |write_kvs: &dyn Fn(&mut Vec<u8>), kv_count: u64| {
        let mut b = Vec::new();
        put_u32(&mut b, MAGIC);
        put_u32(&mut b, 3);
        put_u64(&mut b, 0);
        put_u64(&mut b, kv_count);
        write_kvs(&mut b);
        while b.len() % 32 != 0 {
            b.push(0);
        }
        b
    };

    let dup = make(
        &|b| {
            put_str(b, "dup.key");
            put_u32(b, 4);
            put_u32(b, 1);
            put_str(b, "dup.key");
            put_u32(b, 4);
            put_u32(b, 2);
        },
        2,
    );
    assert!(parse(&dup).is_err());

    let wrong_align = make(
        &|b| {
            put_str(b, "general.alignment");
            put_u32(b, 5);
            put_u32(b, 32);
        },
        1,
    );
    assert!(parse(&wrong_align).is_err());

    let wrong_arch = make(
        &|b| {
            put_str(b, "general.architecture");
            put_u32(b, 4);
            put_u32(b, 7);
        },
        1,
    );
    assert!(parse(&wrong_arch).is_err());

    let empty_orig_name = make(
        &|b| {
            put_str(b, "comfy.gguf.orig_shape.");
            put_u32(b, 5);
            put_u32(b, 16);
        },
        1,
    );
    assert!(parse(&empty_orig_name).is_err());

    let empty_orig_arr = make(
        &|b| {
            put_str(b, "comfy.gguf.orig_shape.w");
            put_u32(b, 9);
            put_u32(b, 5);
            put_u64(b, 0);
        },
        1,
    );
    assert!(parse(&empty_orig_arr).is_err());

    let bad_empty_elem = make(
        &|b| {
            put_str(b, "bad.array");
            put_u32(b, 9);
            put_u32(b, 99);
            put_u64(b, 0);
        },
        1,
    );
    assert!(parse(&bad_empty_elem).is_err());

    let bad_bool = make(
        &|b| {
            put_str(b, "flags");
            put_u32(b, 9);
            put_u32(b, 7);
            put_u64(b, 2);
            b.extend_from_slice(&[1, 2]);
        },
        1,
    );
    assert!(parse(&bad_bool).is_err());

    let valid_skipped = make(
        &|b| {
            put_str(b, "scores");
            put_u32(b, 9);
            put_u32(b, 6);
            put_u64(b, 4);
            b.extend_from_slice(&[0u8; 16]);
            put_str(b, "tokens");
            put_u32(b, 9);
            put_u32(b, 8);
            put_u64(b, 2);
            put_str(b, "hello");
            put_str(b, "world");
            put_str(b, "comfy.gguf.orig_shape.w");
            put_u32(b, 9);
            put_u32(b, 5);
            put_u64(b, 2);
            put_u32(b, 16);
            put_u32(b, 32);
        },
        3,
    );
    let parsed = parse(&valid_skipped).expect("valid skipped arrays");
    assert_eq!(parsed.orig_shapes.get("w"), Some(&vec![16, 32]));
}

#[test]
fn indexed_tensor_lookup_handles_miss_and_rejects_duplicate_names() -> Result<()> {
    let tmp = TempGguf::new(&synthetic())?;
    let file = GgufFile::open(&tmp.0)?;
    assert!(file.tensor("f32.tensor").is_some());
    assert!(file.tensor("q4.tensor").is_some());
    assert!(file.tensor("missing.tensor").is_none());

    let mut dup = Vec::new();
    put_u32(&mut dup, MAGIC);
    put_u32(&mut dup, 3);
    put_u64(&mut dup, 2);
    put_u64(&mut dup, 0);
    for off in [0u64, 32] {
        put_str(&mut dup, "same");
        put_u32(&mut dup, 1);
        put_u64(&mut dup, 4);
        put_u32(&mut dup, 0);
        put_u64(&mut dup, off);
    }
    while dup.len() % 32 != 0 {
        dup.push(0);
    }
    dup.extend_from_slice(&[0u8; 64]);
    assert!(parse(&dup).is_err());

    // Overlapping tensor data ranges must be rejected.
    let mut overlap = Vec::new();
    put_u32(&mut overlap, MAGIC);
    put_u32(&mut overlap, 3);
    put_u64(&mut overlap, 2);
    put_u64(&mut overlap, 0);
    for (name, off) in [("a", 0u64), ("b", 32u64)] {
        put_str(&mut overlap, name);
        put_u32(&mut overlap, 1);
        put_u64(&mut overlap, 16); // 64 bytes each: 0..64 overlaps 32..96
        put_u32(&mut overlap, 0);
        put_u64(&mut overlap, off);
    }
    while overlap.len() % 32 != 0 {
        overlap.push(0);
    }
    overlap.extend_from_slice(&[0u8; 128]);
    assert!(parse(&overlap).is_err());

    // Empty tensor name must be rejected.
    let mut empty_name = Vec::new();
    put_u32(&mut empty_name, MAGIC);
    put_u32(&mut empty_name, 3);
    put_u64(&mut empty_name, 1);
    put_u64(&mut empty_name, 0);
    put_str(&mut empty_name, "");
    put_u32(&mut empty_name, 1);
    put_u64(&mut empty_name, 4);
    put_u32(&mut empty_name, 0);
    put_u64(&mut empty_name, 0);
    while empty_name.len() % 32 != 0 {
        empty_name.push(0);
    }
    empty_name.extend_from_slice(&[0u8; 32]);
    assert!(parse(&empty_name).is_err());
    Ok(())
}
