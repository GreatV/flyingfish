use super::super::*;

fn archive_with_payload(pickle: &[u8], payload: &[u8], method: u16) -> Vec<u8> {
    zip_members(
        &[
            ("model/data.pkl", pickle),
            ("model/data/0", payload),
            ("model/byteorder", b"little".as_slice()),
            ("model/version", b"3\n".as_slice()),
            ("model/.data/serialization_id", b"12345678".as_slice()),
        ],
        method,
    )
}

fn archive(pickle: &[u8], method: u16) -> Vec<u8> {
    let payload = [1.25f32.to_le_bytes(), (-2.5f32).to_le_bytes()].concat();
    archive_with_payload(pickle, &payload, method)
}

fn zip_members(members: &[(&str, &[u8])], method: u16) -> Vec<u8> {
    let mut data = Vec::new();
    let mut directory = Vec::new();
    for &(name, value) in members {
        let offset = data.len() as u32;
        let mut crc = !0u32;
        for &b in value {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(crc & 1));
            }
        }
        let crc = !crc;
        data.extend_from_slice(&0x04034b50u32.to_le_bytes());
        data.extend_from_slice(&[0; 4]);
        data.extend_from_slice(&method.to_le_bytes());
        data.extend_from_slice(&[0; 4]);
        data.extend_from_slice(&crc.to_le_bytes());
        for _ in 0..2 {
            data.extend_from_slice(&(value.len() as u32).to_le_bytes());
        }
        data.extend_from_slice(&(name.len() as u16).to_le_bytes());
        data.extend_from_slice(&[0; 2]);
        data.extend_from_slice(name.as_bytes());
        data.extend_from_slice(value);
        directory.extend_from_slice(&0x02014b50u32.to_le_bytes());
        directory.extend_from_slice(&[0; 6]);
        directory.extend_from_slice(&method.to_le_bytes());
        directory.extend_from_slice(&[0; 4]);
        directory.extend_from_slice(&crc.to_le_bytes());
        for _ in 0..2 {
            directory.extend_from_slice(&(value.len() as u32).to_le_bytes());
        }
        directory.extend_from_slice(&(name.len() as u16).to_le_bytes());
        directory.extend_from_slice(&[0; 12]);
        directory.extend_from_slice(&offset.to_le_bytes());
        directory.extend_from_slice(name.as_bytes());
    }
    let start = data.len() as u32;
    data.extend_from_slice(&directory);
    data.extend_from_slice(&0x06054b50u32.to_le_bytes());
    data.extend_from_slice(&[0; 4]);
    for _ in 0..2 {
        data.extend_from_slice(&(members.len() as u16).to_le_bytes());
    }
    data.extend_from_slice(&(directory.len() as u32).to_le_bytes());
    data.extend_from_slice(&start.to_le_bytes());
    data.extend_from_slice(&[0; 2]);
    data
}

fn pickle(offset: u8) -> Vec<u8> {
    pickle_storage(offset, 2)
}

fn pkl_str(data: &mut Vec<u8>, value: &str) {
    data.push(b'X');
    data.extend_from_slice(&(value.len() as u32).to_le_bytes());
    data.extend_from_slice(value.as_bytes());
}

fn pickle_storage(offset: u8, count: u8) -> Vec<u8> {
    let mut data = b"\x80\x02ccollections\nOrderedDict\n)R(".to_vec();
    pkl_str(&mut data, "weight");
    data.extend_from_slice(b"ctorch._utils\n_rebuild_tensor_v2\n((");
    pkl_str(&mut data, "storage");
    data.extend_from_slice(b"ctorch\nFloatStorage\n");
    pkl_str(&mut data, "0");
    pkl_str(&mut data, "cuda:0");
    data.extend_from_slice(&[b'K', count, b't', b'Q', b'K', offset]);
    data.extend_from_slice(b"K\x02\x85K\x01\x85\x89ccollections\nOrderedDict\n)RtRu.");
    data
}

#[test]
fn stored_zip_module_metadata_accepts_versions_1_and_2_and_rejects_3() -> Result<()> {
    let floats = [1.25f32.to_le_bytes(), (-2.5f32).to_le_bytes()].concat();
    let no_id = zip_members(
        &[
            ("ckpt/data.pkl", pickle(0).as_slice()),
            ("ckpt/data/0", floats.as_slice()),
            ("ckpt/byteorder", b"little".as_slice()),
            ("ckpt/version", b"3\n".as_slice()),
        ],
        0,
    );
    ensure!(
        stored_zip_tensors(&no_id).is_err(),
        "missing serialization ID accepted"
    );
    let make = |meta_value: &[u8]| -> Vec<u8> {
        let mut pkl = pickle(0);
        assert_eq!(pkl.pop(), Some(b'.'));
        pkl.extend_from_slice(b"}(");
        pkl_str(&mut pkl, "_metadata");
        pkl.extend_from_slice(b"}(");
        pkl_str(&mut pkl, "discriminator.main.12");
        pkl.extend_from_slice(meta_value);
        pkl.extend_from_slice(b"uub.");
        zip_members(
            &[
                ("ckpt/data.pkl", pkl.as_slice()),
                ("ckpt/data/0", floats.as_slice()),
                ("ckpt/byteorder", b"little".as_slice()),
                ("ckpt/version", b"3\n".as_slice()),
                ("ckpt/.data/serialization_id", b"1234".as_slice()),
            ],
            0,
        )
    };
    let version_dict = |ver_bytes: &[u8]| -> Vec<u8> {
        let mut d = b"}(".to_vec();
        pkl_str(&mut d, "version");
        d.extend_from_slice(ver_bytes);
        d.push(b'u');
        d
    };
    for ver in [1u8, 2] {
        let tensors = stored_zip_tensors(&make(&version_dict(&[b'K', ver])))?;
        ensure!(
            tensors.len() == 1 && tensors["weight"].shape == [2],
            "version {ver} rejected"
        );
    }
    let mut str_v2 = Vec::new();
    pkl_str(&mut str_v2, "2");
    for (label, bad) in [
        ("version 3", version_dict(&[b'K', 3])),
        ("string version", version_dict(&str_v2)),
        ("non-dict entry", vec![b'K', 1]),
    ] {
        ensure!(stored_zip_tensors(&make(&bad)).is_err(), "{label} accepted");
    }
    Ok(())
}

#[test]
fn stored_zip_nonzero_offset_view_and_invalid_metadata() -> Result<()> {
    let data = archive(&pickle(0), 0);
    let tensors = stored_zip_tensors(&data)?;
    ensure!(
        tensors.len() == 1 && tensors["weight"].shape == [2],
        "valid stored tensor layout"
    );
    let tensor = &tensors["weight"];
    ensure!(
        data[tensor.range.clone()] == [1.25f32.to_le_bytes(), (-2.5f32).to_le_bytes()].concat(),
        "valid stored tensor bytes"
    );
    ensure!(
        stored_zip_tensors(&archive(&pickle(1), 0)).is_err(),
        "wrong storage offset accepted"
    );
    // A contiguous view at a nonzero offset over a larger storage (the
    // multitalker RNNT LSTM gate weights share one storage).
    let view_storage = [
        1.25f32.to_le_bytes(),
        (-2.5f32).to_le_bytes(),
        0.5f32.to_le_bytes(),
    ]
    .concat();
    let view_data = archive_with_payload(&pickle_storage(1, 3), &view_storage, 0);
    let tensors = stored_zip_tensors(&view_data)?;
    let tensor = &tensors["weight"];
    ensure!(
        tensor.shape == [2]
            && view_data[tensor.range.clone()]
                == [(-2.5f32).to_le_bytes(), 0.5f32.to_le_bytes()].concat(),
        "viewed stored tensor bytes"
    );
    ensure!(
        stored_zip_tensors(&archive(&pickle_storage(2, 3), 0)).is_err(),
        "view past the storage end accepted"
    );
    let mut unknown = pickle(0);
    unknown[2] = 0xff;
    ensure!(
        stored_zip_tensors(&archive(&unknown, 0)).is_err(),
        "unknown opcode accepted"
    );
    ensure!(
        stored_zip_tensors(&archive(&pickle(0), 8)).is_err(),
        "compressed member accepted"
    );
    // Exact shared-storage aliases (e.g. tied SnakeBeta modules) are accepted, while partial
    // overlaps are rejected.
    let mut shared = b"\x80\x02ccollections\nOrderedDict\n)R(".to_vec();
    for (name, off) in [("a", 0u8), ("b", 0u8)] {
        pkl_str(&mut shared, name);
        shared.extend_from_slice(b"ctorch._utils\n_rebuild_tensor_v2\n((");
        pkl_str(&mut shared, "storage");
        shared.extend_from_slice(b"ctorch\nFloatStorage\n");
        pkl_str(&mut shared, "0");
        pkl_str(&mut shared, "cpu");
        shared.extend_from_slice(&[b'K', 3, b't', b'Q', b'K', off]);
        shared.extend_from_slice(b"K\x02\x85K\x01\x85\x89ccollections\nOrderedDict\n)RtR");
    }
    shared.extend_from_slice(b"u.");
    let aliased = stored_zip_tensors(&archive_with_payload(&shared, &view_storage, 0))?;
    ensure!(
        aliased["a"].range == aliased["b"].range,
        "shared storage ranges differ"
    );
    let mut partial = b"\x80\x02ccollections\nOrderedDict\n)R(".to_vec();
    for (name, off) in [("a", 0u8), ("b", 1u8)] {
        pkl_str(&mut partial, name);
        partial.extend_from_slice(b"ctorch._utils\n_rebuild_tensor_v2\n((");
        pkl_str(&mut partial, "storage");
        partial.extend_from_slice(b"ctorch\nFloatStorage\n");
        pkl_str(&mut partial, "0");
        pkl_str(&mut partial, "cpu");
        partial.extend_from_slice(&[b'K', 3, b't', b'Q', b'K', off]);
        partial.extend_from_slice(b"K\x02\x85K\x01\x85\x89ccollections\nOrderedDict\n)RtR");
    }
    partial.extend_from_slice(b"u.");
    ensure!(
        stored_zip_tensors(&archive_with_payload(&partial, &view_storage, 0)).is_err(),
        "partially overlapping storage accepted"
    );
    Ok(())
}

#[test]
#[ignore = "CPU published NAF checkpoint; set FF_MODEL to its directory"]
fn stored_zip_tensor_layout_rejects_invalid_metadata() -> Result<()> {
    let root = std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let checkpoint = MappedCheckpoint::open_component(&root, "naf_release.pth")?;
    ensure!(checkpoint.index.weight_map.len() == 37, "NAF key count");
    let mut elements = 0;
    for name in checkpoint.index.weight_map.keys() {
        let tensor = checkpoint.tensor(name)?;
        let values = checkpoint.f32_tensor(name, tensor.shape())?;
        ensure!(values.iter().all(|v| v.is_finite()), "nonfinite NAF {name}");
        elements += values.len();
    }
    ensure!(elements == 662544, "NAF storage element count");
    println!("PASS stored_zip_tensor_layout naf_keys=37 naf_elements={elements}");
    Ok(())
}

fn temp_nemo(bytes: &[u8]) -> Result<std::path::PathBuf> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "ff-nemo-{}-{}.nemo",
        std::process::id(),
        COUNT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&path, bytes)?;
    Ok(path)
}

#[test]
fn nemo_checkpoint_reads_the_tar_stored_zip_member() -> Result<()> {
    let nemo = temp_nemo(&tar_archive(&[(
        "model_weights.ckpt",
        &archive(&pickle(0), 0),
    )]))?;
    let checkpoint = MappedCheckpoint::open_nemo(&nemo)?;
    std::fs::remove_file(&nemo)?;
    ensure!(
        checkpoint.index.weight_map.len() == 1
            && checkpoint.index.weight_map.contains_key("weight"),
        "nemo tensor names"
    );
    let tensor = checkpoint.tensor("weight")?;
    ensure!(
        tensor.shape() == [2] && tensor.data().len() == 8,
        "nemo tensor view"
    );
    let values = checkpoint.f32_tensor("weight", tensor.shape())?;
    ensure!(values == [1.25, -2.5], "nemo tensor bytes");
    println!("PASS nemo_checkpoint member=1 tensors=1 bytes_exact=true");
    Ok(())
}

#[test]
fn nemo_checkpoint_rejects_tar_and_payload_defects() -> Result<()> {
    let valid = archive(&pickle(0), 0);
    let base = tar_archive(&[("model_weights.ckpt", &valid)]);
    let header = base.len() - 1024 - valid.len().div_ceil(512) * 512 - 512;
    let mut nonregular = base.clone();
    nonregular[header + 156] = b'2';
    let mut truncated = base.clone();
    truncated[header + 124] = b'7';
    let mut corrupt = base;
    corrupt[512 + 40 + valid.len() / 2] ^= 0xff;
    for (label, bytes) in [
        (
            "missing member",
            tar_archive(&[("model_config.yaml", b"key: value\n")]),
        ),
        ("non-regular member", nonregular),
        ("truncated member", truncated),
        ("payload checksum", corrupt),
    ] {
        let path = temp_nemo(&bytes)?;
        let rejected = MappedCheckpoint::open_nemo(&path).is_err();
        std::fs::remove_file(&path)?;
        ensure!(rejected, "{label} accepted");
    }
    Ok(())
}

#[test]
#[ignore = "published parakeet_realtime_eou_120m-v1 archive; set FF_EOU_NEMO and FF_EOU_MANIFEST"]
fn nemo_checkpoint_matches_the_published_manifest() -> Result<()> {
    let nemo = std::env::var("FF_EOU_NEMO").context("FF_EOU_NEMO missing")?;
    let manifest_path = std::env::var("FF_EOU_MANIFEST").context("FF_EOU_MANIFEST missing")?;
    let checkpoint = MappedCheckpoint::open_nemo(std::path::Path::new(&nemo))?;
    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest_path)?)?;
    let tensors = manifest["tensors"]
        .as_object()
        .context("manifest tensors missing")?;
    ensure!(
        checkpoint.index.weight_map.len() == tensors.len(),
        "nemo tensor count {} against manifest {}",
        checkpoint.index.weight_map.len(),
        tensors.len()
    );
    let mut params = 0usize;
    for (name, entry) in tensors {
        let tensor = checkpoint.tensor(name)?;
        let shape = entry["shape"]
            .as_array()
            .context("manifest shape")?
            .iter()
            .map(|v| Ok(v.as_u64().context("manifest dim")? as usize))
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            tensor.shape() == shape,
            "nemo tensor {name} shape {:?} against manifest {shape:?}",
            tensor.shape()
        );
        let bytes = entry["bytes"].as_u64().context("manifest bytes")? as usize;
        ensure!(tensor.data().len() == bytes, "nemo tensor {name} bytes");
        params += shape.iter().product::<usize>();
    }
    let expected = manifest["state_params"]
        .as_u64()
        .context("manifest params")? as usize;
    ensure!(
        params == expected,
        "nemo params {params} against {expected}"
    );
    let members = manifest["tar_members"]
        .as_object()
        .context("manifest members")?;
    ensure!(members.len() == 5, "manifest member count");
    let map = unsafe { memmap2::MmapOptions::new().map(&std::fs::File::open(&nemo)?)? };
    for (name, size) in members {
        let range = tar_member(&map, name)?;
        ensure!(
            range.len() == size.as_u64().context("member size")? as usize,
            "member {name} size"
        );
    }
    println!(
        "PASS nemo_published_manifest tensors={} params={} members=5",
        tensors.len(),
        params
    );
    Ok(())
}
