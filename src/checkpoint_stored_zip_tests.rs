use super::*;
use std::path::PathBuf;

fn archive(pickle: &[u8], method: u16) -> Vec<u8> {
    let payload = [1.25f32.to_le_bytes(), (-2.5f32).to_le_bytes()].concat();
    zip_members(
        &[
            ("model/data.pkl", pickle),
            ("model/data/0", payload.as_slice()),
            ("model/byteorder", b"little".as_slice()),
            ("model/version", b"3\n".as_slice()),
            ("model/.data/serialization_id", b"12345678".as_slice()),
        ],
        method,
    )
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

fn pickle_storage(offset: u8, count: u8) -> Vec<u8> {
    let mut data = b"\x80\x02ccollections\nOrderedDict\n)R(".to_vec();
    fn string(data: &mut Vec<u8>, value: &str) {
        data.push(b'X');
        data.extend_from_slice(&(value.len() as u32).to_le_bytes());
        data.extend_from_slice(value.as_bytes());
    }
    string(&mut data, "weight");
    data.extend_from_slice(b"ctorch._utils\n_rebuild_tensor_v2\n((");
    string(&mut data, "storage");
    data.extend_from_slice(b"ctorch\nFloatStorage\n");
    string(&mut data, "0");
    string(&mut data, "cuda:0");
    data.extend_from_slice(&[b'K', count, b't', b'Q', b'K', offset]);
    data.extend_from_slice(b"K\x02\x85K\x01\x85\x89ccollections\nOrderedDict\n)RtRu.");
    data
}

#[test]
#[ignore = "weights; FF_MAGI2_PREVIEW (its sibling turbo_vae directory)"]
fn magi2_turbo_vae_training_checkpoint_reads_its_ema_state() -> Result<()> {
    let preview = PathBuf::from(std::env::var_os("FF_MAGI2_PREVIEW").context("FF_MAGI2_PREVIEW")?);
    let dir = preview
        .parent()
        .context("preview parent")?
        .join("turbo_vae");
    let checkpoint =
        MappedCheckpoint::open_training_state(&dir, "checkpoint.ckpt", "ema_state_dict")?;
    let names: Vec<&String> = checkpoint.index.weight_map.keys().collect();
    let decoder = names
        .iter()
        .filter(|n| n.starts_with("module.decoder."))
        .count();
    let heads = names
        .iter()
        .filter(|n| n.starts_with("module.aligned_feature_projection_heads."))
        .count();
    println!(
        "MAGI2_TURBO_VAE_EMA tensors={} decoder={decoder} aligned_heads={heads}",
        names.len()
    );
    ensure!(
        names.len() == 88 && decoder == 80 && heads == 8,
        "EMA state holds {} tensors: {decoder} decoder, {heads} aligned heads",
        names.len()
    );
    Ok(())
}

#[test]
fn training_checkpoint_selects_its_state_dict() -> Result<()> {
    fn string(data: &mut Vec<u8>, value: &str) {
        data.push(b'X');
        data.extend_from_slice(&(value.len() as u32).to_le_bytes());
        data.extend_from_slice(value.as_bytes());
    }
    fn tensor(data: &mut Vec<u8>, storage: &str, key: &str, count: u8, shape: &[u8]) {
        data.extend_from_slice(b"ctorch._utils\n_rebuild_tensor_v2\n((");
        string(data, "storage");
        data.extend_from_slice(format!("ctorch\n{storage}\n").as_bytes());
        string(data, key);
        string(data, "cpu");
        data.extend_from_slice(&[b'K', count, b't', b'Q', b'K', 0, b'(']);
        for &dim in shape {
            data.extend_from_slice(&[b'K', dim]);
        }
        data.extend_from_slice(b"t(");
        if !shape.is_empty() {
            data.extend_from_slice(&[b'K', 1]);
        }
        data.extend_from_slice(b"t\x89ccollections\nOrderedDict\n)RtR");
    }
    let mut pkl = b"\x80\x02}(".to_vec();
    string(&mut pkl, "epoch");
    pkl.extend_from_slice(b"K\x05");
    string(&mut pkl, "optimizer_state");
    pkl.extend_from_slice(b"}(K\x00}(");
    string(&mut pkl, "step");
    tensor(&mut pkl, "LongStorage", "1", 1, &[]);
    string(&mut pkl, "lr");
    pkl.push(b'G');
    pkl.extend_from_slice(&1e-4f64.to_be_bytes());
    string(&mut pkl, "flags");
    pkl.extend_from_slice(b"](N\x88eu");
    pkl.extend_from_slice(b"u");
    string(&mut pkl, "state_dict");
    pkl.extend_from_slice(b"ccollections\nOrderedDict\n)R(");
    string(&mut pkl, "weight");
    tensor(&mut pkl, "FloatStorage", "0", 2, &[2]);
    pkl.extend_from_slice(b"uu.");
    let floats = [1.25f32.to_le_bytes(), (-2.5f32).to_le_bytes()].concat();
    let step = 7i64.to_le_bytes();
    let data = zip_members(
        &[
            ("ckpt/data.pkl", pkl.as_slice()),
            ("ckpt/data/0", floats.as_slice()),
            ("ckpt/data/1", step.as_slice()),
            ("ckpt/byteorder", b"little".as_slice()),
            ("ckpt/version", b"3\n".as_slice()),
            ("ckpt/.data/serialization_id", b"1234".as_slice()),
        ],
        0,
    );
    let tensors = stored_zip_tensors(&data, Some("state_dict"))?;
    ensure!(
        tensors.len() == 1 && tensors["weight"].shape == [2],
        "selected state {:?}",
        tensors.keys().collect::<Vec<_>>()
    );
    ensure!(
        data[tensors["weight"].range.clone()] == floats,
        "selected tensor bytes"
    );
    ensure!(
        stored_zip_tensors(&data, None).is_err(),
        "a training checkpoint root read as a state dict"
    );
    ensure!(
        stored_zip_tensors(&data, Some("optimizer_state")).is_err(),
        "optimizer state read as a state dict"
    );
    Ok(())
}

#[test]
fn stored_zip_without_serialization_id_names_the_member() {
    let payload = [1.25f32.to_le_bytes(), (-2.5f32).to_le_bytes()].concat();
    let data = zip_members(
        &[
            ("model/data.pkl", pickle(0).as_slice()),
            ("model/data/0", payload.as_slice()),
            ("model/byteorder", b"little".as_slice()),
            ("model/version", b"3\n".as_slice()),
        ],
        0,
    );
    let err = match stored_zip_tensors(&data, None) {
        Ok(_) => panic!("a stored ZIP without a serialization ID must error"),
        Err(err) => err,
    };
    assert!(
        err.to_string().contains(".data/serialization_id missing"),
        "unexpected error: {err}"
    );
}

#[test]
fn stored_zip_module_metadata_accepts_versions_1_and_2_and_rejects_3() -> Result<()> {
    fn string(data: &mut Vec<u8>, value: &str) {
        data.push(b'X');
        data.extend_from_slice(&(value.len() as u32).to_le_bytes());
        data.extend_from_slice(value.as_bytes());
    }
    let make = |meta_value: &[u8]| -> Vec<u8> {
        let mut pkl = pickle(0);
        assert_eq!(pkl.pop(), Some(b'.'));
        pkl.extend_from_slice(b"}(");
        string(&mut pkl, "_metadata");
        pkl.extend_from_slice(b"}(");
        string(&mut pkl, "discriminator.main.12");
        pkl.extend_from_slice(meta_value);
        pkl.extend_from_slice(b"uub.");
        let floats = [1.25f32.to_le_bytes(), (-2.5f32).to_le_bytes()].concat();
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
        string(&mut d, "version");
        d.extend_from_slice(ver_bytes);
        d.push(b'u');
        d
    };
    let v1 = stored_zip_tensors(&make(&version_dict(&[b'K', 1])), None)?;
    ensure!(
        v1.len() == 1 && v1["weight"].shape == [2],
        "version 1 rejected"
    );
    let v2 = stored_zip_tensors(&make(&version_dict(&[b'K', 2])), None)?;
    ensure!(
        v2.len() == 1 && v2["weight"].shape == [2],
        "version 2 rejected"
    );
    let mut str_v2 = Vec::new();
    string(&mut str_v2, "2");
    for (label, bad) in [
        ("version 3", version_dict(&[b'K', 3])),
        ("string version", version_dict(&str_v2)),
        ("non-dict entry", vec![b'K', 1]),
    ] {
        let err = match stored_zip_tensors(&make(&bad), None) {
            Ok(_) => anyhow::bail!("{label} accepted"),
            Err(err) => err,
        };
        ensure!(
            err.to_string().contains("discriminator.main.12"),
            "{label} error must name the module: {err}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "CPU published NAF checkpoint; set FF_MODEL to its directory"]
fn stored_zip_tensor_layout_rejects_invalid_metadata() -> Result<()> {
    let data = archive(&pickle(0), 0);
    let tensors = stored_zip_tensors(&data, None)?;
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
        stored_zip_tensors(&archive(&pickle(1), 0), None).is_err(),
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
    let view_data = zip_members(
        &[
            ("model/data.pkl", pickle_storage(1, 3).as_slice()),
            ("model/data/0", view_storage.as_slice()),
            ("model/byteorder", b"little".as_slice()),
            ("model/version", b"3\n".as_slice()),
        ],
        0,
    );
    let tensors = stored_zip_tensors(&view_data, None)?;
    let tensor = &tensors["weight"];
    ensure!(
        tensor.shape == [2]
            && view_data[tensor.range.clone()]
                == [(-2.5f32).to_le_bytes(), 0.5f32.to_le_bytes()].concat(),
        "viewed stored tensor bytes"
    );
    ensure!(
        stored_zip_tensors(&archive(&pickle_storage(2, 3), 0), None).is_err(),
        "view past the storage end accepted"
    );
    let mut unknown = pickle(0);
    unknown[2] = 0xff;
    ensure!(
        stored_zip_tensors(&archive(&unknown, 0), None).is_err(),
        "unknown opcode accepted"
    );
    ensure!(
        stored_zip_tensors(&archive(&pickle(0), 8), None).is_err(),
        "compressed member accepted"
    );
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
    println!(
        "PASS stored_zip_tensor_layout valid=1 wrong_offset=rejected unknown_opcode=rejected compressed_member=rejected"
    );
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
    let missing = tar_archive(&[("model_config.yaml", b"key: value\n")]);
    let path = temp_nemo(&missing)?;
    let error = MappedCheckpoint::open_nemo(&path)
        .err()
        .context("missing member accepted")?;
    ensure!(
        error
            .to_string()
            .contains("tar member missing: model_weights.ckpt"),
        "missing member error"
    );
    std::fs::remove_file(&path)?;

    let mut nonregular = tar_archive(&[("model_weights.ckpt", &valid)]);
    let typeflag = nonregular.len() - 1024 - valid.len().div_ceil(512) * 512 - 512 + 156;
    nonregular[typeflag] = b'2';
    let path = temp_nemo(&nonregular)?;
    let error = MappedCheckpoint::open_nemo(&path)
        .err()
        .context("non-regular member accepted")?;
    ensure!(
        error.to_string().contains("not a regular file"),
        "non-regular member error"
    );
    std::fs::remove_file(&path)?;

    let mut truncated = tar_archive(&[("model_weights.ckpt", &valid)]);
    let size_field = truncated.len() - 1024 - valid.len().div_ceil(512) * 512 - 512 + 124;
    truncated[size_field] = b'7';
    let path = temp_nemo(&truncated)?;
    let error = MappedCheckpoint::open_nemo(&path)
        .err()
        .context("truncated member accepted")?;
    ensure!(
        error.to_string().contains("truncated"),
        "truncated member error"
    );
    std::fs::remove_file(&path)?;

    let mut corrupt = tar_archive(&[("model_weights.ckpt", &valid)]);
    let pickle_payload = 512 + 40 + valid.len() / 2;
    corrupt[pickle_payload] ^= 0xff;
    let path = temp_nemo(&corrupt)?;
    let error = MappedCheckpoint::open_nemo(&path)
        .err()
        .context("payload checksum accepted")?;
    ensure!(
        error.to_string().contains("checksum mismatch"),
        "payload checksum error"
    );
    std::fs::remove_file(&path)?;
    println!(
        "PASS nemo_checkpoint_rejects missing_member=true non_regular=true truncated=true payload_checksum=true"
    );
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
