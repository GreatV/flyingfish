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
        "../../../tests/data/deepseek41-flash-config.json"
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
    let mut wrong = spec;
    wrong
        .deepseek_v41
        .as_mut()
        .unwrap()
        .index_source_layer_ids
        .swap(0, 1);
    assert!(latent_owners(&wrong).is_err());
    Ok(())
}

/// Per-layer ring extents [window, head_dim] codes and [window, head_dim/32]
/// scales (window 128, head_dim 512) and the 40-layer state total.
#[test]
fn latent_ring_extents_match_the_window_geometry() {
    let spec = deepseek_spec();
    assert_eq!(
        latent_ring_extents(&spec).unwrap(),
        (128 * 512, 128 * (512 / 32))
    );
    let per_layer = 128 * 512 + 128 * 16;
    assert_eq!(per_layer, 67_584);
    assert_eq!(spec.layers.len(), 40);
    assert_eq!(spec.layers.len() * per_layer, 2_703_360);
    let mut bad = spec.clone();
    bad.head_dim = 513;
    let error = latent_ring_extents(&bad).unwrap_err().to_string();
    assert!(error.contains("multiple of 32"), "{error}");
    let mut bad = spec;
    bad.layers[0].sliding_window = None;
    let error = latent_ring_extents(&bad).unwrap_err().to_string();
    assert!(error.contains("window"), "{error}");
}
