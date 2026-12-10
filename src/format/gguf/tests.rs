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

fn header(tensors: u64, kvs: u64) -> Vec<u8> {
    let mut b = Vec::new();
    put_u32(&mut b, MAGIC);
    put_u32(&mut b, 3);
    put_u64(&mut b, tensors);
    put_u64(&mut b, kvs);
    b
}

fn pad32(b: &mut Vec<u8>) {
    b.resize(b.len().next_multiple_of(32), 0);
}

fn synthetic() -> Vec<u8> {
    let mut b = header(2, 2);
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
    pad32(&mut b);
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
    let f32t = file.tensor("f32.tensor").context("f32.tensor missing")?;
    ensure!(
        f32t.ggml_type == GgmlType::F32
            && f32t.dims == [4, 8]
            && f32t.offset == 0
            && f32t.nbytes == 128,
        "f32.tensor mismatch: {f32t:?}"
    );
    let q4 = file.tensor("q4.tensor").context("q4.tensor missing")?;
    ensure!(
        q4.ggml_type == GgmlType::Q4_0 && q4.dims == [32, 2] && q4.offset == 128 && q4.nbytes == 36,
        "q4.tensor mismatch: {q4:?}"
    );
    ensure!(file.tensors().count() == 2, "tensor iterator count");
    assert!(file.tensor("missing.tensor").is_none());
    Ok(())
}

#[test]
fn truncated_file_is_rejected() {
    let bytes = synthetic();
    assert!(parse(&bytes[..bytes.len() / 2]).is_err());

    let mut bad_magic = bytes;
    bad_magic[0] = b'X';
    assert!(parse(&bad_magic).is_err());

    let mut too_many = header(64, 0);
    too_many.resize(96, 0);
    assert!(parse(&too_many).is_err());

    let mut bad_arr = header(0, 1);
    put_str(&mut bad_arr, "arr");
    put_u32(&mut bad_arr, 9);
    put_u32(&mut bad_arr, 5);
    put_u64(&mut bad_arr, 1 << 40);
    assert!(parse(&bad_arr).is_err());

    let nested = |levels: usize| {
        let mut bytes = header(0, 1);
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
    assert!(parse(&nested(MAX_META_NESTING as usize + 1)).is_err());
    assert!(parse(&nested(MAX_META_NESTING as usize)).is_ok());

    let mut big_name = header(1, 0);
    put_u64(&mut big_name, 1 << 30);
    big_name.resize(128, 0);
    assert!(parse(&big_name).is_err());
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
fn metadata_strict_validation_rejects_duplicates_wrong_types_and_bad_arrays() {
    let make = |kv_count: u64, write_kvs: fn(&mut Vec<u8>)| {
        let mut b = header(0, kv_count);
        write_kvs(&mut b);
        pad32(&mut b);
        b
    };
    type BadKvCase = (u64, fn(&mut Vec<u8>));
    let bad: [BadKvCase; 7] = [
        (2, |b| {
            put_str(b, "dup.key");
            put_u32(b, 4);
            put_u32(b, 1);
            put_str(b, "dup.key");
            put_u32(b, 4);
            put_u32(b, 2);
        }),
        (1, |b| {
            put_str(b, "general.alignment");
            put_u32(b, 5);
            put_u32(b, 32);
        }),
        (1, |b| {
            put_str(b, "general.architecture");
            put_u32(b, 4);
            put_u32(b, 7);
        }),
        (1, |b| {
            put_str(b, "comfy.gguf.orig_shape.");
            put_u32(b, 5);
            put_u32(b, 16);
        }),
        (1, |b| {
            put_str(b, "comfy.gguf.orig_shape.w");
            put_u32(b, 9);
            put_u32(b, 5);
            put_u64(b, 0);
        }),
        (1, |b| {
            put_str(b, "bad.array");
            put_u32(b, 9);
            put_u32(b, 99);
            put_u64(b, 0);
        }),
        (1, |b| {
            put_str(b, "flags");
            put_u32(b, 9);
            put_u32(b, 7);
            put_u64(b, 2);
            b.extend_from_slice(&[1, 2]);
        }),
    ];
    for (kv_count, write_kvs) in bad {
        assert!(parse(&make(kv_count, write_kvs)).is_err());
    }

    let valid_skipped = make(3, |b| {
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
    });
    let parsed = parse(&valid_skipped).expect("valid skipped arrays");
    assert_eq!(parsed.orig_shapes.get("w"), Some(&vec![16, 32]));
}

#[test]
fn indexed_tensor_lookup_handles_miss_and_rejects_duplicate_names() {
    let make_tensors = |entries: &[(&str, u64, u64)], payload: usize| {
        let mut b = header(entries.len() as u64, 0);
        for &(name, len, offset) in entries {
            put_str(&mut b, name);
            put_u32(&mut b, 1);
            put_u64(&mut b, len);
            put_u32(&mut b, 0);
            put_u64(&mut b, offset);
        }
        pad32(&mut b);
        b.resize(b.len() + payload, 0);
        b
    };
    // Duplicate tensor names, overlapping data ranges (0..64 vs 32..96), and empty name.
    assert!(parse(&make_tensors(&[("same", 4, 0), ("same", 4, 32)], 64)).is_err());
    assert!(parse(&make_tensors(&[("a", 16, 0), ("b", 16, 32)], 128)).is_err());
    assert!(parse(&make_tensors(&[("", 4, 0)], 32)).is_err());
}
