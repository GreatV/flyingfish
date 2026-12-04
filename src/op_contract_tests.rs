use super::*;

#[test]
fn model_fields_determine_mixer_work_and_state_capacity() -> Result<()> {
    let root = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/q38-config.json"
    )))?;
    let mut model = crate::model_spec::ModelSpec::qwen(&root, &serde_json::Value::Null)?;
    let original = GdnSpec::from_model(&model)?;
    let work = crate::work_layout::RowWorkSpec::new(&model)?;
    assert_eq!((work.projection, work.mixer, work.ab), (14336, 6144, 96));
    assert_eq!(original.state_bytes()?, 48 * 128 * 128 * 4);
    assert_eq!(
        FullAttentionSpec::from_model(&model)?.kernel_module()?,
        "tcmqa_d256"
    );
    assert_eq!(original.kernel_suffix()?, "");
    assert_eq!(original.gate_kernel()?, "q38_gdn_gates");
    model.hidden = 2048;
    model.q_heads = 16;
    model.kv_heads = 2;
    model.q_width = 4096;
    model.gdn.as_mut().unwrap().value_heads = 32;
    let changed = GdnSpec::from_model(&model)?;
    let attention = FullAttentionSpec::from_model(&model)?;
    let work = crate::work_layout::RowWorkSpec::new(&model)?;
    assert_eq!((work.projection, work.mixer, work.ab), (9216, 4096, 64));
    assert_eq!(changed.state_bytes()?, 32 * 128 * 128 * 4);
    assert_eq!(changed.history_bytes()?, 8192 * 3 * 4);
    assert_eq!(attention.kernel_module()?, "tcmqa_d256_q16_kv2");
    assert_eq!(changed.kernel_suffix()?, "_h32");
    assert_eq!(changed.gate_kernel()?, "gdn_gates_h32");
    assert_eq!(original.snapshot_limit()?, 5);
    assert_eq!(changed.snapshot_limit()?, 16);
    let unsupported = GdnSpec { hv: 64, ..changed };
    assert!(
        unsupported
            .kernel_suffix()
            .unwrap_err()
            .to_string()
            .contains("hv=64")
    );
    assert!(
        unsupported
            .gate_kernel()
            .unwrap_err()
            .to_string()
            .contains("hv=64")
    );
    let unsupported = FullAttentionSpec {
        hq: 16,
        hkv: 8,
        ..attention
    };
    assert!(
        unsupported
            .kernel_module()
            .unwrap_err()
            .to_string()
            .contains("hq=16 hkv=8")
    );
    assert_eq!(
        (attention.hq, attention.hkv, changed.conv_dim()?),
        (16, 2, 8192)
    );
    assert_eq!(
        model.architecture,
        crate::model_spec::Architecture::Qwen35Text
    );
    Ok(())
}

#[test]
fn attention_workspace_covers_each_bound_head_geometry() -> Result<()> {
    for (hq, hkv, rotary_dim) in [(24, 4, 64), (16, 2, 64), (8, 2, 256)] {
        let spec = FullAttentionSpec {
            hq,
            hkv,
            rotary_dim,
            ..FullAttentionSpec::q38()
        };
        for rows in [1, 2, 5, 8, 37, 512, 4096] {
            let w = AttentionWorkspace::new(&spec, rows, 8192, 128)?;
            let aligned = |n: u64| (n + 255) & !255;
            let elements = u64::from(rows.min(64)) * u64::from(hq) * 64;
            assert_eq!(w.p_sum, aligned(elements * 4));
            assert_eq!(w.p_out, 2 * aligned(elements * 4));
            assert_eq!(w.k_norm, w.p_out + aligned(elements * 256 * 4));
            assert_eq!(
                w.bytes - w.k_norm,
                aligned(u64::from(rows) * u64::from(hkv) * 256 * 2)
            );
        }
    }
    let unsupported = FullAttentionSpec {
        hkv: 8,
        hq: 16,
        ..FullAttentionSpec::q38()
    };
    assert!(AttentionWorkspace::new(&unsupported, 1, 8192, 128).is_err());
    Ok(())
}

#[test]
fn dsa_metadata_capacity_and_padding() -> Result<()> {
    let base = DsaMeta {
        prefix: 0,
        valid_rows: 4,
        key_count: 4,
        capacity: 4,
        first_key: 0,
        reserved: [0; 3],
    };
    let mut defects = 0;
    for (name, meta, expected) in [
        (
            "append_overwrite",
            DsaMeta {
                valid_rows: 5,
                key_count: 5,
                ..base
            },
            false,
        ),
        (
            "all_padding",
            DsaMeta {
                first_key: 4,
                ..base
            },
            true,
        ),
    ] {
        let accepted = meta.validate(4).is_ok();
        defects += usize::from(accepted != expected);
        println!("DSA_METADATA case={name} accepted={accepted} expected={expected}");
    }
    let overflow = DsaSpec::glm53().state_bytes(u32::MAX).is_ok();
    defects += usize::from(overflow);
    println!("DSA_METADATA case=state_i32_capacity accepted={overflow} expected=false");
    ensure!(defects == 0, "DEFECT DSA metadata count={defects}");
    Ok(())
}

#[test]
fn dsa_state_and_index_workspace_cover_production_bounds() -> Result<()> {
    let spec = DsaSpec::glm53();
    assert_eq!(spec.state_bytes(4096)?, 6_582_304);
    assert_eq!(spec.index_workspace_bytes(1)?, 12_304);
    for capacity in [3u32, 4, 2047, 2048, 2051, 4096, 1_048_576] {
        let pools = u64::from(capacity.div_ceil(4));
        let expected = u64::from(capacity) * (512 * 2 + 257 * 2 + 4) + pools * (128 * 2 + 4) + 32;
        assert_eq!(spec.state_bytes(capacity)?, expected);
        for rows in [1, 5, 512] {
            assert_eq!(spec.index_workspace_bytes(rows)?, 12_304 * u64::from(rows));
        }
        let meta = DsaMeta {
            prefix: capacity as i32 - 1,
            valid_rows: 1,
            key_count: capacity as i32,
            capacity: capacity as i32,
            first_key: 0,
            reserved: [0; 3],
        };
        meta.validate(capacity)?;
    }
    let direct = DsaSpec {
        kv_form: DsaKvForm::Direct,
        pool: 1,
        index_topk: 512,
        qk_dim: 512,
        v_dim: 512,
        ..spec
    };
    direct.validate()?;
    assert!(DsaMeta::default().validate(4096).is_err());
    let root = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/glm53-flash-config.json"
    )))?;
    let model = crate::model_spec::ModelSpec::glm5_next(
        &root,
        &serde_json::json!({"eos_token_id": [154820, 154827, 154829]}),
    )?;
    assert_eq!(DsaSpec::from_model(&model)?, spec);
    Ok(())
}

#[test]
fn kernel_dispatch_and_workspace_reject_invalid_specs_and_i32_bounds() {
    let bad_attn = FullAttentionSpec {
        d: 128,
        ..FullAttentionSpec::q38()
    };
    assert!(bad_attn.kernel_module().is_err());

    let bad_rotary = FullAttentionSpec {
        rotary_dim: 128,
        ..FullAttentionSpec::q38()
    };
    assert!(bad_rotary.kernel_module().is_err());

    let bad_gdn_head = GdnSpec {
        dk: 64,
        ..GdnSpec::q38()
    };
    assert!(bad_gdn_head.kernel_suffix().is_err());
    assert!(bad_gdn_head.gate_kernel().is_err());

    let bad_gdn_chan = GdnSpec {
        gate_mode: GdnGateMode::PerChannel { lower_bound: None },
        hk: 16,
        hv: 48,
        ..GdnSpec::q38()
    };
    assert!(bad_gdn_chan.kernel_suffix().is_err());
    assert!(bad_gdn_chan.gate_kernel().is_err());

    assert!(AttentionWorkspace::new(&FullAttentionSpec::q38(), 1, 64, 128).is_err());
    let cap_over_i32_d = (i32::MAX as u32 / 256) + 1;
    assert!(AttentionWorkspace::new(&FullAttentionSpec::q38(), 1, cap_over_i32_d, 128).is_err());

    assert!(
        DsaSpec::glm53()
            .index_workspace_bytes(i32::MAX as u32 + 1)
            .is_err()
    );
}
