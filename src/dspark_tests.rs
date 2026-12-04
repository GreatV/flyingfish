use super::*;
#[test]
fn rejection_commits_only_matching_prefix_and_target_bonus() {
    assert_eq!(
        accept(&[3, 4, 5], &[3, 7, 5, 8]).unwrap(),
        Accept {
            proposals: 1,
            bonus: 7
        }
    );
    assert_eq!(
        accept(&[3, 4, 5], &[9, 4, 5, 8]).unwrap(),
        Accept {
            proposals: 0,
            bonus: 9
        }
    );
    assert_eq!(
        accept(&[3, 4, 5], &[3, 4, 5, 8]).unwrap(),
        Accept {
            proposals: 3,
            bonus: 8
        }
    );
    assert!(accept(&[3, 4, 5], &[3, 4, 5]).is_err());
    let unconstrained = VerifyCostSchedule::UNCONSTRAINED;
    assert_eq!(
        select_verify_rows(&[0.5; 15], MIN_MOE_VERIFY_ROWS, &unconstrained).unwrap(),
        2
    );
    assert_eq!(
        select_verify_rows(
            &[
                0.85, 0.79, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99,
                0.99
            ],
            MIN_MOE_VERIFY_ROWS,
            &unconstrained,
        )
        .unwrap(),
        2
    );
    assert_eq!(
        select_verify_rows(
            &[
                0.95, 0.85, 0.80, 0.79, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99,
                0.99
            ],
            MIN_MOE_VERIFY_ROWS,
            &unconstrained,
        )
        .unwrap(),
        4
    );
    assert_eq!(
        select_verify_rows(&[0.95; 15], MIN_MOE_VERIFY_ROWS, &unconstrained).unwrap(),
        MAX_MOE_VERIFY_ROWS
    );
    for value in [
        2.0,
        -f32::EPSILON,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        let mut confidences = [0.9; 15];
        confidences[0] = value;
        assert!(select_verify_rows(&confidences, 2, &unconstrained).is_err());
        confidences[0] = 0.0;
        confidences[14] = value;
        assert!(select_verify_rows(&confidences, 2, &unconstrained).is_err());
    }
    assert_eq!(
        select_verify_rows(&[0.0; 15], 2, &unconstrained).unwrap(),
        2
    );
    assert_eq!(
        select_verify_rows(&[1.0; 15], 2, &unconstrained).unwrap(),
        MAX_MOE_VERIFY_ROWS
    );
    assert!(select_verify_rows(&[0.9; 15], 1, &unconstrained).is_err());
    assert!(select_verify_rows(&[0.9; 6], 2, &unconstrained).is_err());
}

#[test]
fn fetch_cost_schedule_adapts_across_residency_regimes() -> Result<()> {
    use crate::experts::{
        catalogue::{ExpertGeometry, ExpertLayout},
        plan::{Admission, Capacity, ServiceCell, ServiceTable, admission_budget, equal_slots},
    };
    use crate::model_spec::{ExpertFormat, LinearFormat, ModelSpec};
    let bf16_model = ModelSpec::minicpm(
        &serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/minicpm-config.json"
        )))?,
        &serde_json::json!({"eos_token_id":[248044,248046]}),
    )?;
    let mut fp8_model = bf16_model.clone();
    fp8_model.linear_format = LinearFormat::Fp8E4m3Channel;
    fp8_model.expert_format = Some(ExpertFormat::Fp8W8a16);
    let fp8_non_expert =
        crate::checkpoint::MappedCheckpoint::planned_non_expert_decode_bytes(&fp8_model)?;
    let bf16_non_expert =
        crate::checkpoint::MappedCheckpoint::planned_non_expert_decode_bytes(&bf16_model)?;
    ensure!(
        fp8_non_expert == 3_606_467_840 && bf16_non_expert == 3_878_872_320,
        "unexpected MiniCPM non-expert decode tensor bytes fp8={fp8_non_expert} bf16={bf16_non_expert}"
    );
    let geometry = ExpertGeometry::from_model(&fp8_model)?;
    let fp8_layout = ExpertLayout::new(ExpertFormat::Fp8W8a16, &geometry)?;
    let bf16_layout = ExpertLayout::new(ExpertFormat::Bf16, &geometry)?;
    ensure!(
        fp8_layout.projection_bytes() == (2_099_200, 1_052_672)
            && bf16_layout.projection_bytes() == (4_194_304, 2_097_152),
        "unexpected expert projection byte split fp8={:?} bf16={:?}",
        fp8_layout.projection_bytes(),
        bf16_layout.projection_bytes()
    );
    let draft = DraftConfig {
        model_type: "qwen3".into(),
        architectures: vec!["Qwen3DSparkModel".into()],
        dtype: "bfloat16".into(),
        hidden_size: 2048,
        intermediate_size: 6144,
        num_hidden_layers: 5,
        num_attention_heads: 8,
        num_key_value_heads: 2,
        head_dim: 256,
        vocab_size: 248144,
        draft_vocab_size: 248144,
        rms_norm_eps: 1e-6,
        block_size: 15,
        mask_token_id: 248076,
        target_layer_ids: vec![3, 11, 19, 27, 35],
        num_target_layers: 40,
        markov_rank: 256,
        markov_head_type: "vanilla".into(),
        projector_type: "dspark".into(),
        rope_parameters: Rope {
            rope_theta: 1e7,
            rope_type: "default".into(),
            rope_dim: Some(256),
        },
        staged: None,
    };
    let cold_freq = vec![vec![0.0; geometry.experts as usize]; geometry.layers as usize];
    let skewed_freq: Vec<Vec<f64>> = (0..geometry.layers as usize)
        .map(|layer| {
            (0..geometry.experts as usize)
                .map(|expert| {
                    let rank = (expert * 173 + layer * 37) % (geometry.experts as usize);
                    1.0 / ((rank as f64 + 2.5).powf(1.05))
                })
                .collect()
        })
        .collect();
    let make_table = |grid: &[(u32, u32, f64)]| -> Result<ServiceTable> {
        ServiceTable::new(
            "test",
            grid.iter()
                .map(|&(rows, experts, seconds)| ServiceCell {
                    workers: 24,
                    rows,
                    experts,
                    seconds,
                })
                .collect(),
        )
    };
    let fp8_4090_service = make_table(&[
        (1, 1, 0.0001205),
        (1, 2, 0.0002298),
        (1, 4, 0.0004531),
        (1, 8, 0.0009117),
        (2, 1, 0.0002290),
        (2, 2, 0.0004567),
        (2, 4, 0.0008996),
        (2, 8, 0.0017913),
        (5, 1, 0.0005646),
        (5, 2, 0.0011233),
        (5, 4, 0.0022498),
        (5, 8, 0.0044884),
        (8, 1, 0.0008990),
        (8, 2, 0.0017870),
        (8, 4, 0.0035705),
        (8, 8, 0.0071404),
    ])?;
    let rates_4090 = [1_008.1e9, 0.0, 19.66e9, 18.68e9];
    let fp8_4090_admission = Admission {
        budget_bytes_per_token: admission_budget(
            &geometry,
            &fp8_4090_service,
            rates_4090[2],
            rates_4090[3],
            2,
        )?,
    };
    let fp8_slot_bytes = fp8_layout.slot_bytes();
    let full_capacity = Capacity {
        layout: fp8_layout.clone(),
        span_rows: 1024,
        wave_rows: 1024,
        device_expert_bytes: 10240 * fp8_slot_bytes,
        peer_expert_bytes: 0,
        host_expert_bytes: 10240 * fp8_slot_bytes,
        gpu0_layers: 40,
        slots_per_layer: vec![256; 40],
        host_blocks: 10240,
        spare_blocks: 28,
        disk_bytes: 0,
        worker_count: 24,
        disk_workers: 0,
        prefill_staging_slots: 2,
        pinned: true,
    };
    let l2_4090 = [75_497_472, 0];
    let full = VerifyCostSchedule::derive(
        &draft,
        (&fp8_model, fp8_non_expert),
        (&full_capacity, fp8_4090_admission, &fp8_4090_service, 2),
        (rates_4090, l2_4090),
        &[],
        &skewed_freq,
    )?;
    ensure!(
        full.max_rows == MAX_MOE_VERIFY_ROWS
            && select_verify_rows(&[0.80; 15], MIN_MOE_VERIFY_ROWS, &full)? == MAX_MOE_VERIFY_ROWS,
        "full-resident schedule regressed: {full:?}"
    );

    let mut fp8_4090_capacity = full_capacity.clone();
    fp8_4090_capacity.slots_per_layer = equal_slots(4634, 40)?;
    fp8_4090_capacity.device_expert_bytes = 4634 * fp8_slot_bytes;
    let fp8_4090 = VerifyCostSchedule::derive(
        &draft,
        (&fp8_model, fp8_non_expert),
        (&fp8_4090_capacity, fp8_4090_admission, &fp8_4090_service, 2),
        (rates_4090, l2_4090),
        &[],
        &skewed_freq,
    )?;
    ensure!(
        fp8_4090.max_rows == MAX_MOE_VERIFY_ROWS
            && select_verify_rows(&[0.80; 15], MIN_MOE_VERIFY_ROWS, &fp8_4090)? < 7
            && select_verify_rows(&[0.97; 15], MIN_MOE_VERIFY_ROWS, &fp8_4090)?
                == MAX_MOE_VERIFY_ROWS,
        "4090 FP8 host-backed schedule failed discriminator: {fp8_4090:?}"
    );

    let a4000_service = make_table(&[
        (1, 1, 0.0001500),
        (1, 2, 0.0002870),
        (1, 4, 0.0005660),
        (1, 8, 0.0011390),
        (2, 1, 0.0002860),
        (2, 2, 0.0005710),
        (2, 4, 0.0011240),
        (2, 8, 0.0022390),
        (5, 1, 0.0007050),
        (5, 2, 0.0014040),
        (5, 4, 0.0028120),
        (5, 8, 0.0056100),
        (8, 1, 0.0011240),
        (8, 2, 0.0022340),
        (8, 4, 0.0044630),
        (8, 8, 0.0089250),
    ])?;
    let uniform_cost = |count| {
        VerifyCostSchedule::derive(
            &draft,
            (&fp8_model, fp8_non_expert),
            (&full_capacity, fp8_4090_admission, &fp8_4090_service, 2),
            (rates_4090, l2_4090),
            &[],
            &vec![vec![count; 256]; 40],
        )
    };
    ensure!(uniform_cost(f64::MAX)? == uniform_cost(1.0)?);
    let rates_a4000 = [448.1e9, 448.1e9, 13.09e9, 13.09e9];
    let a4000_admission = Admission {
        budget_bytes_per_token: admission_budget(
            &geometry,
            &a4000_service,
            rates_a4000[2],
            rates_a4000[3],
            2,
        )?,
    };
    let mut peer_slots = equal_slots(1390, 21)?;
    peer_slots.extend(std::iter::repeat_n(256, 19));
    let peer_capacity = Capacity {
        layout: fp8_layout,
        span_rows: 1024,
        wave_rows: 1024,
        device_expert_bytes: 1390 * fp8_slot_bytes,
        peer_expert_bytes: 19 * 256 * fp8_slot_bytes,
        host_expert_bytes: 21 * 256 * fp8_slot_bytes,
        gpu0_layers: 21,
        slots_per_layer: peer_slots,
        host_blocks: 21 * 256,
        spare_blocks: 16,
        disk_bytes: 0,
        worker_count: 24,
        disk_workers: 0,
        prefill_staging_slots: 2,
        pinned: true,
    };
    let peer_transfers = [
        (4096u64, 200.0e6, 200.0e6),
        (8 << 20, 8.2e9, 8.2e9),
        (68 << 20, 10.6e9, 10.6e9),
    ];
    let peer_cost = |cap: &Capacity| {
        VerifyCostSchedule::derive(
            &draft,
            (&fp8_model, fp8_non_expert),
            (cap, a4000_admission, &a4000_service, 2),
            (rates_a4000, [4_194_304, 4_194_304]),
            &peer_transfers,
            &skewed_freq,
        )
    };
    let mut wrong = peer_capacity.clone();
    wrong.layout = bf16_layout.clone();
    ensure!(peer_cost(&wrong).is_err());
    let mut partial = peer_capacity.clone();
    partial.slots_per_layer[21] -= 1;
    ensure!(peer_cost(&partial).is_err());
    let fp8_peer = VerifyCostSchedule::derive(
        &draft,
        (&fp8_model, fp8_non_expert),
        (&peer_capacity, a4000_admission, &a4000_service, 2),
        (rates_a4000, [4_194_304, 4_194_304]),
        &peer_transfers,
        &skewed_freq,
    )?;
    ensure!(
        fp8_peer.max_rows == MAX_MOE_VERIFY_ROWS
            && select_verify_rows(&[0.80; 15], MIN_MOE_VERIFY_ROWS, &fp8_peer)? < 7
            && select_verify_rows(&[0.97; 15], MIN_MOE_VERIFY_ROWS, &fp8_peer)?
                == MAX_MOE_VERIFY_ROWS,
        "2xA4000 peer-backed schedule failed discriminator: {fp8_peer:?}"
    );

    let bf16_service = make_table(&[
        (1, 1, 0.0001227),
        (1, 2, 0.0002309),
        (1, 4, 0.0004059),
        (1, 8, 0.0008052),
        (2, 1, 0.0001024),
        (2, 2, 0.0002542),
        (2, 4, 0.0005042),
        (2, 8, 0.0010606),
        (5, 1, 0.0001511),
        (5, 2, 0.0004135),
        (5, 4, 0.0008455),
        (5, 8, 0.0019198),
        (8, 1, 0.0001580),
        (8, 2, 0.0003348),
        (8, 4, 0.0006500),
        (8, 8, 0.0013023),
    ])?;
    let rates_4090_bf16 = [1_008.1e9, 0.0, 19.71e9, 18.77e9];
    let bf16_admission = Admission {
        budget_bytes_per_token: admission_budget(
            &geometry,
            &bf16_service,
            rates_4090_bf16[2],
            rates_4090_bf16[3],
            2,
        )?,
    };
    let bf16_slot_bytes = bf16_layout.slot_bytes();
    let bf16_unbacked_capacity = Capacity {
        layout: bf16_layout,
        span_rows: 1024,
        wave_rows: 1024,
        device_expert_bytes: 2283 * bf16_slot_bytes,
        peer_expert_bytes: 0,
        host_expert_bytes: 7966 * bf16_slot_bytes,
        gpu0_layers: 40,
        slots_per_layer: equal_slots(2283, 40)?,
        host_blocks: 7966,
        spare_blocks: 14,
        disk_bytes: 0,
        worker_count: 24,
        disk_workers: 0,
        prefill_staging_slots: 2,
        pinned: true,
    };
    for freq in [&cold_freq, &skewed_freq] {
        let bf16_4090 = VerifyCostSchedule::derive(
            &draft,
            (&bf16_model, bf16_non_expert),
            (&bf16_unbacked_capacity, bf16_admission, &bf16_service, 2),
            (rates_4090_bf16, l2_4090),
            &[],
            freq,
        )?;
        ensure!(
            (MIN_MOE_VERIFY_ROWS..=6).contains(&bf16_4090.max_rows)
                && select_verify_rows(&[0.99; 15], MIN_MOE_VERIFY_ROWS, &bf16_4090)? <= 6,
            "4090 BF16 unbacked schedule failed cap discriminator: {bf16_4090:?}"
        );
    }
    let bf16_unbacked = VerifyCostSchedule::derive(
        &draft,
        (&bf16_model, bf16_non_expert),
        (&bf16_unbacked_capacity, bf16_admission, &bf16_service, 2),
        (rates_4090_bf16, l2_4090),
        &[],
        &skewed_freq,
    )?;
    let mut bf16_backed_control = bf16_unbacked_capacity;
    bf16_backed_control.host_blocks = 10240;
    let bf16_backed = VerifyCostSchedule::derive(
        &draft,
        (&bf16_model, bf16_non_expert),
        (&bf16_backed_control, bf16_admission, &bf16_service, 2),
        (rates_4090_bf16, l2_4090),
        &[],
        &skewed_freq,
    )?;
    ensure!(
        bf16_backed.max_rows > bf16_unbacked.max_rows,
        "negative control failed: host-backed perturbation did not relax BF16 max_rows ({:?} vs {:?})",
        bf16_backed.max_rows,
        bf16_unbacked.max_rows
    );
    Ok(())
}

#[test]
fn distinct_expert_probability_preserves_rare_observations() {
    for p in [0.0, 2f64.powi(-60), 0.125, 0.5, 1.0] {
        let mut cumulative = 0.0;
        for k in 1..=8 {
            cumulative = next_occupancy(cumulative, p);
            let enumerated: f64 = (1u32..1 << k)
                .map(|mask| {
                    let hits = mask.count_ones() as i32;
                    p.powi(hits) * (1.0 - p).powi(k - hits)
                })
                .sum();
            assert!((cumulative - enumerated).abs() <= 32.0 * f64::EPSILON * enumerated);
        }
    }
    let p = 2f64.powi(-60);
    assert_eq!(
        (0..8).fold(0.0, |u, _| next_occupancy(u, p)),
        2f64.powi(-57)
    );
}

#[test]
fn target_capture_metadata_preserves_slots_and_rejects_bad_extents() -> Result<()> {
    for ids in [[37, 38, 39], [39, 37, 38]] {
        check_capture_layers(&ids, 40, 3)?;
    }
    for ids in [[37, 37, 39], [37, 38, 40]] {
        ensure!(check_capture_layers(&ids, 40, 3).is_err());
    }
    ensure!(check_capture_layers(&[37, 38], 40, 3).is_err());
    let target: Config = serde_json::from_value(serde_json::json!({
        "model_type":"llama", "hidden_size":2048, "intermediate_size":6144,
        "num_hidden_layers":42, "num_attention_heads":16, "num_key_value_heads":2,
        "head_dim":128, "vocab_size":130560, "max_position_embeddings":32768,
        "rms_norm_eps":1e-6, "rope_theta":5000000.0, "rope_scaling":null,
        "hidden_act":"silu", "tie_word_embeddings":false,
        "torch_dtype":"bfloat16", "eos_token_id":[2]
    }))?;
    let ids = [39usize, 1, 30, 10, 20];
    let flat = serde_json::json!({
        "architectures":["Qwen3DSparkModel"], "hidden_size":2048,
        "vocab_size":130560, "num_target_layers":42, "target_layer_ids":ids
    });
    let mut nested = flat.clone();
    nested
        .as_object_mut()
        .context("capture config object")?
        .remove("target_layer_ids");
    nested["dflash_config"] = serde_json::json!({"target_layer_ids":ids});
    let root = std::env::temp_dir().join(format!(
        "flyingfish-capture-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    std::fs::create_dir(&root)?;
    let result = (|| -> Result<()> {
        let write = |value: &serde_json::Value| -> Result<()> {
            Ok(std::fs::write(
                root.join("config.json"),
                serde_json::to_vec(value)?,
            )?)
        };
        for value in [&flat, &nested] {
            write(value)?;
            ensure!(
                read_capture_layers(&root, &target)? == ids,
                "capture slot order changed"
            );
        }
        ensure!(
            serde_json::from_value::<Vec<usize>>(nested["target_layer_ids"].clone()).is_err(),
            "flat-only capture control accepted nested metadata"
        );
        let mut invalid = vec![flat.clone(); 7];
        invalid[0]["dflash_config"] = serde_json::json!({"target_layer_ids":ids});
        invalid[1]["target_layer_ids"] = serde_json::json!([1, 10, 20, 30, 42]);
        invalid[2]["target_layer_ids"] = serde_json::json!([1, 10, 20, 30, 30]);
        invalid[3]["target_layer_ids"] = serde_json::json!([1, 10, 20, 30]);
        invalid[4]["hidden_size"] = serde_json::json!(5120);
        invalid[5]["vocab_size"] = serde_json::json!(248144);
        invalid[6]["num_target_layers"] = serde_json::json!(40);
        for value in invalid {
            write(&value)?;
            ensure!(
                read_capture_layers(&root, &target).is_err(),
                "invalid capture extent admitted"
            );
        }
        let mut full = flat.clone();
        for (name, value) in serde_json::json!({
            "model_type":"qwen3", "dtype":"bfloat16", "intermediate_size":6144,
            "num_hidden_layers":5, "num_attention_heads":16, "num_key_value_heads":2,
            "head_dim":128, "draft_vocab_size":130560, "rms_norm_eps":1e-6,
            "block_size":7, "mask_token_id":75982, "markov_rank":256,
            "markov_head_type":"vanilla", "projector_type":"dspark",
            "rope_parameters":{"rope_theta":5000000.0,"rope_type":"default"}
        })
        .as_object()
        .context("draft fixture object")?
        {
            full[name] = value.clone();
        }
        write(&full)?;
        ensure!(
            DraftConfig::read(&root, &target)?.block_size == 7,
            "dense draft rejected"
        );
        let flat = full.clone();
        let mut hybrid_target = target.clone();
        hybrid_target.intermediate_size = 512;
        hybrid_target.num_attention_heads = 16;
        hybrid_target.head_dim = 256;
        hybrid_target.vocab_size = 248144;
        hybrid_target.num_hidden_layers = 40;
        hybrid_target.rope_theta = 1e7;
        for (name, value) in serde_json::json!({
            "num_attention_heads":8, "head_dim":256, "vocab_size":248144,
            "draft_vocab_size":248144, "num_target_layers":40, "block_size":15,
            "rope_parameters":{"rope_theta":1e7,"rope_type":"default","rope_dim":256}
        })
        .as_object()
        .context("hybrid draft fixture object")?
        {
            full[name] = value.clone();
        }
        let mut nested = serde_json::Map::new();
        for name in [
            "target_layer_ids",
            "mask_token_id",
            "markov_rank",
            "markov_head_type",
            "projector_type",
        ] {
            nested.insert(
                name.into(),
                full.as_object_mut()
                    .context("draft object")?
                    .remove(name)
                    .context("draft field")?,
            );
        }
        nested.insert(
            "target_layer_ids".into(),
            serde_json::json!([3, 11, 19, 27, 35]),
        );
        nested.insert("mask_token_id".into(), serde_json::json!(248076));
        nested.insert("enable_confidence_head".into(), serde_json::json!(true));
        full["dflash_config"] = nested.into();
        write(&full)?;
        let draft = DraftConfig::read(&root, &hybrid_target)?;
        ensure!(
            draft.block_size == 15 && draft.kv_dim() == 512 && draft.qkv_dim() == 3072,
            "draft geometry borrowed target dimensions"
        );
        let model = crate::model_spec::ModelSpec::minicpm(
            &serde_json::from_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/data/minicpm-config.json"
            )))?,
            &serde_json::json!({"eos_token_id":[248044,248046]}),
        )?;
        ensure!(
            draft.verify_rows()? == 16 && draft.target_rows(&model)? == MAX_MOE_VERIFY_ROWS,
            "draft verify extent changed"
        );
        ensure!(
            draft.workspace_row_bytes()? == 13_312,
            "draft row workspace must include projected/context and five KV widths"
        );
        let total = 24usize << 30;
        let mut row_request = crate::prefill::WorkspaceRequest {
            capacity: 16,
            requested: Some(16),
            free_after_resident: total / 16 + 16 * model.hidden as usize * size_of::<half::bf16>(),
            total,
            alignment: 1,
            row_bytes: model.hidden as usize * size_of::<half::bf16>(),
            fixed_transient_bytes: 0,
        };
        ensure!(
            crate::prefill::WorkspaceBudget::new(row_request, |_| Ok(0), Ok).is_ok(),
            "omitted draft-row reserve control did not admit"
        );
        row_request.row_bytes += draft.workspace_row_bytes()?;
        ensure!(
            crate::prefill::WorkspaceBudget::new(row_request, |_| Ok(0), Ok).is_err(),
            "draft rows escaped the workspace budget"
        );
        let verify_rows = draft.target_rows(&model)?;
        let gdn_layers = model
            .layers
            .iter()
            .filter(|layer| layer.mixer == crate::model_spec::Mixer::Gdn)
            .count();
        let gdn = crate::op_contract::GdnSpec::from_model(&model)?;
        let checkpoint = crate::mtp::checkpoint_bytes(&model, verify_rows)?;
        let replay_inputs =
            usize::try_from(gdn.input_row_bytes()?)? * gdn_layers * (verify_rows - 1);
        let snapshot_images = usize::try_from(gdn.image_bytes()?)? * gdn_layers * (verify_rows - 1);
        let expected_state_bytes = checkpoint + replay_inputs;
        let legacy_state_bytes = checkpoint + snapshot_images;
        let state_bytes = draft.target_state_bytes(&model)?;
        ensure!(
            state_bytes == expected_state_bytes && state_bytes < legacy_state_bytes,
            "block15 transaction must retain base GDN checkpoint, 15 replay input rows and 16 KV write slots"
        );
        let geometry = crate::experts::catalogue::ExpertGeometry::from_model(&model)?;
        let slot_bytes = crate::experts::catalogue::ExpertLayout::new(
            crate::model_spec::ExpertFormat::Bf16,
            &geometry,
        )?
        .slot_bytes();
        let base_reserve = usize::try_from(u64::from(geometry.layers + 2) * slot_bytes)?;
        let request = crate::prefill::ExpertWorkspaceRequest {
            mixer: crate::prefill::WorkspaceRequest {
                capacity: 16,
                requested: Some(16),
                free_after_resident: base_reserve + state_bytes / 2,
                total: 24 << 30,
                alignment: 1,
                row_bytes: model.hidden as usize * size_of::<half::bf16>(),
                fixed_transient_bytes: 0,
            },
            span_rows: 16,
            wave_rows: 16,
            wave_workspace_bytes: 0,
            device_headroom_bytes: 0,
            host_fixed_bytes: 0,
            prefill_staging_slots: 1,
            disk_ring_slots: 0,
        };
        let budget = |request| {
            crate::prefill::ExpertWorkspaceBudget::new(request, geometry, slot_bytes, |_| Ok(0), Ok)
        };
        ensure!(
            budget(request).is_ok(),
            "omitted-reserve control did not admit"
        );
        let mut reserved = request;
        reserved.mixer.fixed_transient_bytes = state_bytes;
        ensure!(
            budget(reserved).is_err(),
            "snapshot reserve escaped expert admission"
        );
        let service = crate::experts::plan::ServiceTable::new(
            "test",
            vec![
                crate::experts::plan::ServiceCell {
                    workers: 8,
                    rows: 1,
                    experts: 1,
                    seconds: 0.001,
                },
                crate::experts::plan::ServiceCell {
                    workers: 8,
                    rows: 1,
                    experts: geometry.experts,
                    seconds: 0.02,
                },
            ],
        )?;
        for format in [
            crate::model_spec::ExpertFormat::Bf16,
            crate::model_spec::ExpertFormat::Fp8W8a16,
        ] {
            let layout = crate::experts::catalogue::ExpertLayout::new(format, &geometry)?;
            let format_slot_bytes = layout.slot_bytes();
            let free_bytes = usize::try_from(u64::from(geometry.layers + 2) * format_slot_bytes)?
                + legacy_state_bytes * 2;
            let mut replay_req = request;
            replay_req.mixer.free_after_resident = free_bytes;
            replay_req.mixer.fixed_transient_bytes = state_bytes;
            let mut legacy_req = replay_req;
            legacy_req.mixer.fixed_transient_bytes = legacy_state_bytes;
            let replay_budget = crate::prefill::ExpertWorkspaceBudget::new(
                replay_req,
                geometry,
                format_slot_bytes,
                |_| Ok(0),
                Ok,
            )?;
            let legacy_budget = crate::prefill::ExpertWorkspaceBudget::new(
                legacy_req,
                geometry,
                format_slot_bytes,
                |_| Ok(0),
                Ok,
            )?;
            let select_slots = |b: crate::prefill::ExpertWorkspaceBudget| -> Result<u32> {
                let reserves = b.candidate.reserves;
                let span_rows = b.candidate.span_rows;
                let wave_rows = b.candidate.wave_rows;
                Ok(crate::prefill::ExpertWorkspaceBudget::select(
                    &crate::experts::plan::PlanInputs {
                        geometry,
                        layout: layout.clone(),
                        device_free_bytes: free_bytes as u64,
                        host_available_bytes: 64 << 30,
                        h2d_bytes_per_second: 24e9,
                        d2h_bytes_per_second: 24e9,
                        copy_engines: 2,
                        disk_readers: 2,
                        host_registration_bytes: 64 << 30,
                        service: &service,
                        reserves: &reserves,
                        span_rows,
                        wave_rows,
                    },
                    16,
                    &[b],
                )?
                .1
                .slots_total())
            };
            let replay_persistent = replay_budget
                .candidate
                .reserves
                .persistent_bytes(format_slot_bytes)?;
            let legacy_persistent = legacy_budget
                .candidate
                .reserves
                .persistent_bytes(format_slot_bytes)?;
            let replay_slots = select_slots(replay_budget)?;
            let legacy_slots = select_slots(legacy_budget)?;
            let expected_replay_slots =
                u32::try_from((free_bytes as u64 - replay_persistent) / format_slot_bytes)?;
            let expected_legacy_slots =
                u32::try_from((free_bytes as u64 - legacy_persistent) / format_slot_bytes)?;
            let delta_bytes = (legacy_state_bytes - state_bytes) as u64;
            let min_extra = u32::try_from(delta_bytes / format_slot_bytes)?;
            let max_extra = u32::try_from(delta_bytes.div_ceil(format_slot_bytes))?;
            ensure!(
                replay_slots == expected_replay_slots
                    && legacy_slots == expected_legacy_slots
                    && (min_extra..=max_extra).contains(&(replay_slots - legacy_slots))
                    && min_extra > 0,
                "planner slot gain mismatch for {format:?}: replay={replay_slots} legacy={legacy_slots}"
            );
        }
        let mut invalid_rows = DraftConfig::read(&root, &hybrid_target)?;
        for block in [0, crate::linear_plan::MAX_SKINNY_ROWS, usize::MAX] {
            invalid_rows.block_size = block;
            ensure!(
                invalid_rows.target_rows(&model).is_err(),
                "invalid verify extent admitted block={block}"
            );
        }
        invalid_rows.hidden_size = usize::MAX;
        ensure!(
            invalid_rows.workspace_row_bytes().is_err(),
            "overflowed draft hidden workspace admitted"
        );
        invalid_rows.hidden_size = draft.hidden_size;
        invalid_rows.num_key_value_heads = usize::MAX;
        ensure!(
            invalid_rows.workspace_row_bytes().is_err(),
            "overflowed draft KV workspace admitted"
        );
        println!(
            "PASS draft_workspace_row_bytes={} omitted_reserve=admitted charged_reserve=rejected overflow_controls=2",
            draft.workspace_row_bytes()?
        );
        let mut admitted = Vec::new();
        for (schema, original, target) in
            [("flat", &flat, &target), ("nested", &full, &hybrid_target)]
        {
            for (field, value) in [
                ("attention_mode", serde_json::json!("mha")),
                ("enable_confidence_head", serde_json::json!(false)),
                ("confidence_head_with_markov", serde_json::json!(false)),
                ("confidence_head_alpha", serde_json::json!(0.5)),
                ("attention_bias", serde_json::json!(true)),
                ("mlp_bias", serde_json::json!(true)),
                ("hidden_act", serde_json::json!("gelu")),
                ("sliding_window", serde_json::json!(4096)),
                ("use_sliding_window", serde_json::json!(true)),
                (
                    "layer_types",
                    serde_json::json!(vec!["sliding_attention"; 5]),
                ),
                ("tie_word_embeddings", serde_json::json!(true)),
            ] {
                let mut invalid = original.clone();
                if schema == "nested"
                    && [
                        "attention_mode",
                        "enable_confidence_head",
                        "confidence_head_with_markov",
                        "confidence_head_alpha",
                    ]
                    .contains(&field)
                {
                    invalid["dflash_config"][field] = value;
                } else {
                    invalid[field] = value;
                }
                write(&invalid)?;
                let rejected = DraftConfig::read(&root, target).is_err();
                println!(
                    "DSPARK_CONFIG_REJECTION schema={schema} field={field} rejected={rejected}"
                );
                if !rejected {
                    admitted.push(format!("{schema}.{field}"));
                }
            }
            let mut invalid = original.clone();
            invalid["rope_parameters"]["unknown_rope"] = serde_json::json!(true);
            write(&invalid)?;
            let rejected = DraftConfig::read(&root, target).is_err();
            println!(
                "DSPARK_CONFIG_REJECTION schema={schema} field=rope_parameters.unknown_rope rejected={rejected}"
            );
            if !rejected {
                admitted.push(format!("{schema}.rope_parameters.unknown_rope"));
            }
        }
        let mut invalid = full.clone();
        invalid["dflash_config"]["unknown_draft"] = serde_json::json!(true);
        write(&invalid)?;
        let rejected = DraftConfig::read(&root, &hybrid_target).is_err();
        println!(
            "DSPARK_CONFIG_REJECTION schema=nested field=dflash_config.unknown_draft rejected={rejected}"
        );
        if !rejected {
            admitted.push("nested.dflash_config.unknown_draft".into());
        }
        ensure!(
            admitted.is_empty(),
            "unsupported draft fields admitted: {admitted:?}"
        );
        for (field, value) in [
            ("draft_vocab_size", serde_json::json!(130560)),
            ("block_size", serde_json::json!(65)),
            ("num_attention_heads", serde_json::json!(16)),
            ("enable_confidence_head", serde_json::json!(false)),
            (
                "rope_parameters",
                serde_json::json!({"rope_theta":1e7,"rope_type":"default","rope_dim":64}),
            ),
        ] {
            let mut invalid = full.clone();
            invalid[field] = value;
            write(&invalid)?;
            ensure!(
                DraftConfig::read(&root, &hybrid_target).is_err(),
                "invalid draft geometry admitted"
            );
        }
        Ok(())
    })();
    let cleanup = std::fs::remove_dir_all(root);
    result?;
    cleanup?;
    Ok(())
}
