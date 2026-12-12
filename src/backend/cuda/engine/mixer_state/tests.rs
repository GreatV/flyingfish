use super::*;

#[test]
fn dsa_verify_window_copies_only_touched_rows_and_pools() -> Result<()> {
    for (prefix, expected) in [(2, 3376), (3, 3636), (16382, 3376)] {
        let w = DsaWindow::new(prefix, 2, 16384)?;
        let bytes = w.words.iter().map(|r| r.len() * 2).sum::<usize>()
            + w.ids.iter().map(|r| r.len() * 4).sum::<usize>();
        assert_eq!(bytes, expected);
        assert_eq!(w.ids[0], prefix..prefix + 2);
        assert_eq!(w.ids[1], prefix / 4..(prefix + 2).div_ceil(4));
        assert_eq!(w.ids[2], 0..8);
    }
    assert!(DsaWindow::new(16383, 2, 16384).is_err());
    assert!(DsaWindow::new(usize::MAX, 1, 16384).is_err());
    Ok(())
}

fn deepseek_spec() -> crate::model_spec::ModelSpec {
    let root: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../tests/data/deepseek41-flash-config.json"
    ))
    .unwrap();
    crate::model_spec::ModelSpec::deepseek_v41(&root, &serde_json::Value::Null).unwrap()
}

#[test]
fn compressed_ownership_keeps_kv_and_selection_sources_separate() -> Result<()> {
    let spec = deepseek_spec();
    let owners = latent_owners(&spec)?;
    assert_eq!(&owners[..2], &[None, None]);
    for (layer, mapping) in owners.iter().enumerate().take(40).skip(2) {
        let kv = [2, 8, 14, 20].into_iter().rfind(|&v| v <= layer).unwrap();
        let index = [2, 8, 14, 20, 24, 28, 32, 36]
            .into_iter()
            .rfind(|&v| v <= layer)
            .unwrap();
        assert_eq!(
            *mapping,
            Some(LatentOwners {
                kv,
                index,
                ratio: if layer < 20 { 2 } else { 1 }
            })
        );
    }
    let mut wrong = spec.clone();
    wrong
        .deepseek_v41
        .as_mut()
        .unwrap()
        .kv_source_layer_ids
        .retain(|&v| v != 20);
    assert!(latent_owners(&wrong).is_err());
    let mut wrong = spec.clone();
    wrong
        .deepseek_v41
        .as_mut()
        .unwrap()
        .index_source_layer_ids
        .swap(0, 1);
    assert!(latent_owners(&wrong).is_err());
    assert_eq!(latent_ring_extents(&spec)?, (128 * 512, 128 * 16));
    let mut bad = spec.clone();
    bad.head_dim = 513;
    assert!(latent_ring_extents(&bad).is_err());
    let mut bad = spec;
    bad.layers[0].sliding_window = None;
    assert!(latent_ring_extents(&bad).is_err());
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn compact_kv_dequant_fp16_fault_controls_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = crate::backend::cuda::Device::new(0)?;
    if !device.info.arch.fp16_stored_half() {
        return Ok(());
    }
    device.finish_upload()?;
    let s = &device.stream;
    let capacity = crate::generate::kv::SINK_TOKENS + 128;
    let prefix = crate::generate::kv::SINK_TOKENS + 1;
    let layout = crate::generate::kv::KvFormat::Affine8.layout(capacity, 4, 256)?;
    let mut shared = None;
    let mut kv = CompactKv::new(layout, s, &mut shared)?;
    let k_ring = s.alloc_zeros::<bf16>(4 * layout.ring * 256)?;
    let v_ring = s.alloc_zeros::<bf16>(4 * layout.ring * 256)?;
    let k_out = s.alloc_zeros::<bf16>(4 * capacity * 256)?;
    let v_out = s.alloc_zeros::<bf16>(4 * capacity * 256)?;
    let cursor = [prefix as i32, prefix as i32, 0, 0];
    s.memcpy_htod(&cursor, &mut kv.cursor)?;
    let meta = s.clone_htod(&[prefix as i32, 0, prefix as i32, capacity as i32])?;
    let meta_ref = crate::backend::cuda::contracts::SeqRef {
        ptr: meta.device_ptr(s).0,
    };
    let set_stats = |mean: f32, s_handle: &mut CompactKv| -> Result<()> {
        let mut ks = vec![0.0f32; layout.k_stats];
        let mut vs = vec![0.0f32; layout.v_stats];
        for pair in ks
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .chain(vs.as_chunks_mut::<2>().0.iter_mut())
        {
            pair[0] = mean;
        }
        s.memcpy_htod(&ks, &mut s_handle.k_stats)?;
        s.memcpy_htod(&vs, &mut s_handle.v_stats)?;
        Ok(())
    };
    let run_case = |mean: f32, graph: bool, s_handle: &mut CompactKv| -> Result<()> {
        set_stats(mean, s_handle)?;
        let cache_view = s_handle.view(&k_ring, &v_ring, s);
        if graph {
            crate::backend::cuda::testing::capture(s, || {
                s_handle.dequant_prefix(cache_view, meta_ref, &k_out, &v_out, prefix, s)
            })?
            .launch()?;
        } else {
            s_handle.dequant_prefix(cache_view, meta_ref, &k_out, &v_out, prefix, s)?;
        }
        Ok(())
    };
    run_case(65504.0, false, &mut kv)?;
    run_case(-65504.0, true, &mut kv)?;
    for (label, bad) in [
        ("pos_overflow", 65520.0f32),
        ("neg_overflow", -70000.0),
        ("nan", f32::NAN),
        ("pos_inf", f32::INFINITY),
    ] {
        for graph in [false, true] {
            let err = run_case(bad, graph, &mut kv)
                .expect_err("compact KV dequant overflow/nonfinite escaped");
            ensure!(
                format!("{err:#}").contains("compact KV FP16 output is non-finite or above 65504"),
                "unexpected compact KV fault {label} graph={graph}: {err:#}"
            );
            run_case(65504.0, graph, &mut kv)?;
        }
    }
    Ok(())
}
