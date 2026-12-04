use super::*;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ff-build-cache-test-{tag}-{}-{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn sha256_hex(input: &[u8]) -> String {
    let mut h = Hasher::new();
    h.update(input);
    h.finish_hex()
}

#[test]
fn sha256_matches_fips_vectors_and_frames_strings() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    let mut h1 = Hasher::new();
    h1.update_str("ab");
    h1.update_str("c");
    let mut h2 = Hasher::new();
    h2.update_str("a");
    h2.update_str("bc");
    assert_ne!(h1.finish_hex(), h2.finish_hex());
}

#[test]
fn resolve_cache_dir_and_workers_handle_env_and_out_dir() {
    let out = Path::new("target/debug/build/flyingfish-deadbeef/out");
    assert_eq!(
        resolve_cache_dir(out, None),
        Some(PathBuf::from("target/ff-kernel-cache"))
    );
    let triple_out = Path::new("target/x86_64/release/build/flyingfish-1234/out");
    assert_eq!(
        resolve_cache_dir(triple_out, None),
        Some(PathBuf::from("target/x86_64/ff-kernel-cache"))
    );
    assert_eq!(resolve_cache_dir(Path::new("other/out"), None), None);
    assert_eq!(resolve_cache_dir(out, Some(OsStr::new("off"))), None);
    assert_eq!(resolve_cache_dir(out, Some(OsStr::new(""))), None);
    assert_eq!(
        resolve_cache_dir(out, Some(OsStr::new("custom/cache"))),
        Some(PathBuf::from("custom/cache"))
    );
    assert_eq!(worker_count(Some(OsStr::new("4")), None, 10), 4);
    assert_eq!(
        worker_count(Some(OsStr::new("3")), Some(OsStr::new("8")), 10),
        3
    );
    assert_eq!(
        worker_count(Some(OsStr::new("0")), Some(OsStr::new("6")), 10),
        6
    );
    assert_eq!(worker_count(None, Some(OsStr::new("16")), 3), 3);
    assert_eq!(worker_count(Some(OsStr::new("4")), None, 1), 1);
}

#[test]
fn transitive_include_hash_invalidates_on_header_change_and_is_relocatable() {
    let root_a = TempDir::new("tu-a");
    let root_b = TempDir::new("tu-b");
    for root in [&root_a.0, &root_b.0] {
        fs::create_dir_all(root.join("kernels/sub")).unwrap();
        fs::create_dir_all(root.join("inc/cutlass")).unwrap();
        fs::write(
            root.join("kernels/a.cu"),
            "#include <stdint.h>\n#include \"sub/b.cuh\"\n#include <cutlass/x.h>\n",
        )
        .unwrap();
        fs::write(root.join("kernels/sub/b.cuh"), "#include \"../c.cuh\"\n").unwrap();
        fs::write(root.join("kernels/c.cuh"), "const int V = 1;\n").unwrap();
        fs::write(root.join("kernels/unrelated.cuh"), "const int U = 1;\n").unwrap();
        fs::write(root.join("inc/cutlass/x.h"), "const int X = 7;\n").unwrap();
    }
    let hash_tree = |root: &Path| {
        let mut h = Hasher::default();
        h.update_str(CACHE_SCHEMA);
        let inc = root.join("inc");
        let deps =
            hash_translation_unit(&mut h, root, &root.join("kernels/a.cu"), &[&inc]).unwrap();
        (h.finish_hex(), deps)
    };
    let (ha, deps_a) = hash_tree(&root_a.0);
    let (hb, _) = hash_tree(&root_b.0);
    assert_eq!(ha, hb);
    assert_eq!(
        deps_a,
        vec![
            "inc/cutlass/x.h",
            "kernels/a.cu",
            "kernels/c.cuh",
            "kernels/sub/b.cuh",
        ]
    );
    fs::write(root_a.0.join("kernels/unrelated.cuh"), "const int U = 2;\n").unwrap();
    assert_eq!(hash_tree(&root_a.0).0, ha);
    fs::write(root_a.0.join("kernels/c.cuh"), "const int V = 2;\n").unwrap();
    assert_ne!(hash_tree(&root_a.0).0, ha);
    fs::write(
            root_a.0.join("kernels/a.cu"),
            "/*\n#include \"removed.cuh\"\n*/\n/* lead */ #include /* mid */ \"sub/b.cuh\"\n#include <cutlass/x.h>\n",
        )
        .unwrap();
    let mut h_comment = Hasher::new();
    let comment_deps = hash_translation_unit(
        &mut h_comment,
        &root_a.0,
        &root_a.0.join("kernels/a.cu"),
        &[&root_a.0.join("inc")],
    )
    .unwrap();
    assert_eq!(comment_deps, deps_a);

    assert_eq!(
        normalize_rel(Path::new("../../a.h")),
        Path::new("../../a.h")
    );
    assert_eq!(normalize_rel(Path::new("/../a.h")), Path::new("/a.h"));

    fs::write(root_a.0.join("kernels/m1.cu"), "#include \"m2.cu\"\n").unwrap();
    fs::write(root_a.0.join("kernels/m2.cu"), "#include \"m1.cu\"\n").unwrap();
    let mut hm1 = Hasher::new();
    let mut hm2 = Hasher::new();
    hash_translation_unit(&mut hm1, &root_a.0, &root_a.0.join("kernels/m1.cu"), &[]).unwrap();
    hash_translation_unit(&mut hm2, &root_a.0, &root_a.0.join("kernels/m2.cu"), &[]).unwrap();
    assert_ne!(hm1.finish_hex(), hm2.finish_hex());

    fs::write(root_a.0.join("kernels/a.cu"), "#include \"missing.cuh\"\n").unwrap();
    let mut h_missing = Hasher::new();
    assert!(
        hash_translation_unit(
            &mut h_missing,
            &root_a.0,
            &root_a.0.join("kernels/a.cu"),
            &[]
        )
        .is_err()
    );
}

#[test]
fn directory_tree_hash_skips_target_and_detects_edits() {
    let root = TempDir::new("dir");
    fs::create_dir_all(root.0.join("device/src")).unwrap();
    fs::create_dir_all(root.0.join("device/target/release")).unwrap();
    fs::write(root.0.join("device/src/lib.rs"), "pub fn f() -> u32 { 1 }").unwrap();
    fs::write(root.0.join("device/target/release/out.ptx"), "ignored").unwrap();

    let hash_dev = || {
        let mut h = Hasher::new();
        let deps =
            hash_directory_tree(&mut h, &root.0, &root.0.join("device"), &["target"]).unwrap();
        (h.finish_hex(), deps)
    };
    let (h0, deps) = hash_dev();
    assert_eq!(deps, vec!["device/src/lib.rs"]);
    fs::write(root.0.join("device/target/release/out.ptx"), "changed").unwrap();
    assert_eq!(hash_dev().0, h0);
    fs::write(root.0.join("device/src/lib.rs"), "pub fn f() -> u32 { 2 }").unwrap();
    assert_ne!(hash_dev().0, h0);
}

#[test]
fn cache_round_trip_rejects_corrupt_entries_and_runs_parallel() {
    let root = TempDir::new("store");
    let cache = root.0.join("cache");
    for (tag, ext, kind, payload) in [
        (
            "cubin",
            "cubin",
            ArtifactKind::Cubin,
            &b"\x7fELF\x02\x01\x01\x00test-cubin-bytes"[..],
        ),
        (
            "hsaco",
            "hsaco",
            ArtifactKind::Hsaco,
            &b"__CLANG_OFFLOAD_BUNDLE__test-hsaco"[..],
        ),
        (
            "archive",
            "a",
            ArtifactKind::Archive,
            &b"!<arch>\ntest-archive"[..],
        ),
    ] {
        let key = sha256_hex(tag.as_bytes());
        let src = root.0.join(format!("built-{tag}.{ext}"));
        let dst = root.0.join(format!("out/loaded-{tag}.{ext}"));
        fs::write(&src, payload).unwrap();
        assert!(!try_load(&cache, &key, ext, kind, &dst).unwrap());
        store_atomic(&cache, &key, ext, kind, &src).unwrap();
        assert!(try_load(&cache, &key, ext, kind, &dst).unwrap());
        assert_eq!(fs::read(&dst).unwrap(), payload);

        let bad_src = root.0.join(format!("bad-{tag}.{ext}"));
        fs::write(&bad_src, b"not-valid-magic").unwrap();
        assert!(store_atomic(&cache, &key, ext, kind, &bad_src).is_err());

        fs::write(cache_entry_path(&cache, &key, ext), b"corrupt").unwrap();
        assert!(try_load(&cache, &key, ext, kind, &dst).is_err());
    }

    let jobs: Vec<usize> = (0..16).collect();
    let seen = Mutex::new(vec![false; 16]);
    run_parallel(&jobs, 4, |_w, &idx| {
        seen.lock().unwrap()[idx] = true;
        Ok(())
    })
    .unwrap();
    assert!(seen.into_inner().unwrap().into_iter().all(|v| v));
    let err = run_parallel(
        &jobs,
        4,
        |_w, &idx| {
            if idx == 5 { Err("boom".into()) } else { Ok(()) }
        },
    );
    assert_eq!(err, Err("boom".into()));
}
