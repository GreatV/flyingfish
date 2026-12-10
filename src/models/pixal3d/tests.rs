use super::*;
#[test]
#[ignore = "requires FF_HI3D_MODEL; CPU only"]
fn hi3d_decoder_checkpoint_cpu() -> Result<()> {
    DecoderKind::validate_point_rows(12_000_000)?;
    ensure!(
        DecoderKind::validate_point_rows(12_000_001).is_err(),
        "unsupported residual branch accepted"
    );
    let root = std::env::var_os("FF_HI3D_MODEL").context("FF_HI3D_MODEL required")?;
    let checkpoint =
        DecoderCheckpoint::open(&Path::new(&root).join("vae"), DecoderKind::PointTransformer)?;
    ensure!(
        checkpoint.runtime_bytes == 357_128_768,
        "decoder runtime byte count"
    );
    let mut tensors = checkpoint.mapped.component_tensors()?;
    ensure!(tensors.len() == 144, "published decoder tensor count");
    ensure!(
        tensors.values().map(|t| t.data.len()).sum::<usize>() == 376_614_208,
        "published decoder byte count"
    );
    let name = "decoder.z_to_f.conv.0.weight";
    let original = tensors[name].shape.clone();
    tensors.get_mut(name).context("convolution missing")?.shape = vec![512, 1, 9, 3, 32];
    ensure!(
        checkpoint.kind.validate_tensors(&tensors).is_err(),
        "same-numel convolution extent control accepted"
    );
    tensors.get_mut(name).context("convolution missing")?.shape = original;
    let name = "decoder.dec.dec1.up.upsample.inv_grid_coord";
    let mut wrong = tensors[name].data.to_vec();
    wrong[3 * 8] = 1;
    wrong[5 * 8] = 0;
    tensors.get_mut(name).context("child table missing")?.data = &wrong;
    ensure!(
        checkpoint.kind.validate_tensors(&tensors).is_err(),
        "X/Z child offset control accepted"
    );
    let reference = std::env::var_os("FF_HI3D_DECODER_REFERENCE")
        .context("FF_HI3D_DECODER_REFERENCE required")?;
    let reference = Path::new(&reference);
    let freeze: Value = serde_json::from_slice(&std::fs::read(reference.join("FROZEN.json"))?)?;
    ensure!(
        freeze["M0_complete"] == true && freeze["reference_protocol"] == "PASS",
        "decoder reference freeze is incomplete"
    );
    let maps = std::fs::read(reference.join("CPU-r3/maps.safetensors"))?;
    let maps = safetensors::SafeTensors::deserialize(&maps)?;
    let read = |name: &str| -> Result<Vec<i64>> {
        let tensor = maps.tensor(name)?;
        match tensor.dtype() {
            Dtype::I64 => Ok(tensor
                .data()
                .as_chunks::<8>()
                .0
                .iter()
                .map(|v| i64::from_le_bytes(*v))
                .collect()),
            Dtype::I32 => Ok(tensor
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| i32::from_le_bytes(*v) as i64)
                .collect()),
            _ => anyhow::bail!("invalid sparse map dtype"),
        }
    };
    let cases = freeze["exact_serialization_maps"]
        .as_object()
        .context("serialization cells missing")?;
    ensure!(cases.len() == 9, "serialization case count");
    for (name, _) in cases {
        let name = name
            .strip_prefix("serialization.")
            .context("serialization prefix missing")?;
        let grid = read(&format!("{name}.grid"))?;
        let batch = read(&format!("{name}.batch"))?;
        let coordinates = grid
            .as_chunks::<3>()
            .0
            .iter()
            .zip(batch)
            .map(|(p, b)| {
                Ok([
                    i32::try_from(b)?,
                    i32::try_from(p[0])?,
                    i32::try_from(p[1])?,
                    i32::try_from(p[2])?,
                ])
            })
            .collect::<Result<Vec<_>>>()?;
        let sites = crate::numerics::sparse::SparseSites::new(coordinates)?;
        let actual = sites.serialized_windows(48)?;
        for (suffix, value) in [
            (
                "keys",
                actual
                    .keys
                    .iter()
                    .flatten()
                    .map(|&x| x as i64)
                    .collect::<Vec<_>>(),
            ),
            (
                "order",
                actual.order.iter().flatten().map(|&x| x as i64).collect(),
            ),
            (
                "inverse",
                actual.inverse.iter().flatten().map(|&x| x as i64).collect(),
            ),
            ("pad", actual.pad.iter().map(|&x| x as i64).collect()),
            ("unpad", actual.unpad.iter().map(|&x| x as i64).collect()),
            (
                "cu_seqlens",
                actual.offsets.iter().map(|&x| x as i64).collect(),
            ),
        ] {
            ensure!(
                value == read(&format!("{name}.{suffix}"))?,
                "serialized map {name}.{suffix} differs"
            );
        }
        println!(
            "PASS HI3D_DECODER_MAP case={name} rows={} padded_rows={} windows={} exact=true",
            sites.coordinates().len(),
            actual.pad.len(),
            actual.offsets.len() - 1
        );
    }
    println!(
        "PASS HI3D_DECODER_LOAD tensors=144 published_bytes=376614208 runtime_bytes=357128768 CPU_child_bytes=576 convolutions=27 child_tables=3 missing=0 unexpected=0 initialized=0 physical_extent_control=rejected child_axis_control=rejected"
    );
    Ok(())
}
#[test]
#[ignore = "requires FF_HI3D_MODEL; CPU only"]
fn hi3d_flow_checkpoint_cpu() -> Result<()> {
    let root = std::env::var_os("FF_HI3D_MODEL").context("FF_HI3D_MODEL required")?;
    for component in ["transformer_512", "transformer_1024"] {
        let checkpoint = Hi3DFlowCheckpoint::open(Path::new(&root), component)?;
        let resolution = checkpoint.spec.resolution;
        checkpoint.spec.validate_grid(&[[0, 1, 2]], resolution)?;
        ensure!(
            checkpoint
                .spec
                .validate_grid(&[[0, 1, resolution as i32]], resolution)
                .is_err(),
            "out-of-grid coordinate control accepted"
        );
        if resolution == 128 {
            checkpoint.spec.validate_grid(&[[128, 190, 191]], 192)?;
            ensure!(
                checkpoint
                    .spec
                    .validate_grid(&[[128, 190, 191]], 128)
                    .is_err()
                    && checkpoint.spec.validate_grid(&[[0, 1, 2]], 256).is_err(),
                "training/execution grid control accepted"
            );
        } else {
            ensure!(
                checkpoint.spec.validate_grid(&[[0, 1, 2]], 192).is_err(),
                "low-grid weights accepted for high-grid execution"
            );
        }
        ensure!(
            checkpoint.runtime_bytes == 3_675_626_624,
            "published flow byte count"
        );
        let mut tensors = checkpoint.mapped.component_tensors()?;
        ensure!(tensors.len() == 512, "published flow tensor count");
        let key = "blocks.0.self_attn.q_rms_norm.gamma";
        tensors
            .get_mut(key)
            .context("gain missing")?
            .shape
            .swap(0, 1);
        ensure!(
            checkpoint.spec.validate_tensors(&tensors).is_err(),
            "same-element-count gain axis control accepted"
        );
        tensors
            .get_mut(key)
            .context("gain missing")?
            .shape
            .swap(0, 1);
        tensors
            .get_mut("blocks.0.self_attn.q_rms_norm.gamma")
            .context("gain missing")?
            .dtype = "F16".into();
        ensure!(
            checkpoint.spec.validate_tensors(&tensors).is_err(),
            "cast gain control accepted"
        );
        println!(
            "HI3D_FLOW_LOAD PASS component={component} tensors=512 published_bytes=3675626624 missing=0 unexpected=0 initialized=0 gain_dtype_control=rejected"
        );
    }
    Ok(())
}
#[test]
#[ignore = "requires the published Pixal3D checkpoint; CPU only"]
fn pixal3d_flow_checkpoint_cpu() -> Result<()> {
    let root = std::env::var_os("FF_PIXAL_MODEL").context("FF_PIXAL_MODEL required")?;
    let root = Path::new(&root).join("ckpts");
    for stem in [
        "ss_flow_img_dit_1_3B_64_bf16",
        "ss_flow_img_dit_1_3B_64_bf16_mv",
        "slat_flow_img2shape_dit_1_3B_512_bf16",
        "slat_flow_img2shape_dit_1_3B_1024_bf16",
        "slat_flow_img2shape_dit_1_3B_512_bf16_mv",
        "slat_flow_img2shape_dit_1_3B_1024_bf16_mv",
        "slat_flow_imgshape2tex_dit_1_3B_1024_bf16",
        "slat_flow_imgshape2tex_dit_1_3B_1024_bf16_mv",
    ] {
        let checkpoint = FlowCheckpoint::open(&root, stem)?;
        let expected = if checkpoint.spec.texture() {
            2_808_686_720
        } else if checkpoint.spec.sparse() {
            2_808_490_112
        } else {
            2_715_920_416
        };
        ensure!(
            checkpoint.runtime_bytes == expected,
            "runtime cast inventory differs from definition"
        );
        let mut tensors = checkpoint.mapped.component_tensors()?;
        tensors.remove("blocks.0.self_attn.q_rms_norm.gamma");
        ensure!(
            checkpoint.spec.validate_tensors(&tensors).is_err(),
            "missing Q norm control accepted"
        );
        println!(
            "PASS PIXAL_FLOW_LOAD component={stem} runtime_bytes={expected} missing=0 unexpected=0 new=0 missing_norm_control=rejected"
        );
    }
    Ok(())
}
#[test]
#[ignore = "requires published Pixal3D checkpoints; CPU only"]
fn pixal3d_decoder_checkpoint_cpu() -> Result<()> {
    let root = std::env::var_os("FF_PIXAL_MODEL").context("FF_PIXAL_MODEL required")?;
    for (kind, keys, expected) in [
        (DecoderKind::Structure, 74, 147_585_412),
        (DecoderKind::Shape, 292, 948_598_492),
        (DecoderKind::Texture, 284, 948_567_448),
    ] {
        let checkpoint = DecoderCheckpoint::open(&Path::new(&root).join("ckpts"), kind)?;
        ensure!(
            checkpoint.mapped.index.weight_map.len() == keys,
            "decoder key count differs"
        );
        ensure!(
            checkpoint.runtime_bytes == expected,
            "decoder runtime dtype inventory differs"
        );
        println!(
            "PASS PIXAL_DECODER_LOAD kind={kind:?} keys={keys} runtime_bytes={} missing=0 unexpected=0",
            checkpoint.runtime_bytes
        );
    }
    Ok(())
}
