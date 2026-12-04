use super::*;
use crate::checkpoint::{TensorScope, magi2_preview_expected};

/// `arch_config` of `configs/magi2_preview.json` at publisher commit f68a0f9b.
fn preview_arch() -> Value {
    serde_json::json!({
        "num_layers": 40, "hidden_size": 3072, "head_dim": 128, "num_query_groups": 24,
        "video_in_channels": 48, "audio_in_channels": 64, "text_in_channels": 5120,
        "params_dtype": "bfloat16", "intermediate_factor": 4, "mm_layers": [0, 1, 38, 39],
        "activation_type": "swiglu7", "attn_softcap": -1.0, "attn_gating": {"enable": true},
        "attn_sinks": {"enable": true, "sink_token_num": 1},
        "mhc_config": {"enable": true, "num_stream": 4, "alpha_init": 0.01},
        "moe_config": {
            "num_experts": 256, "top_k": 6, "score_func": "sigmoid", "route_norm": true,
            "route_scale": 4.9, "moe_layers": (2..38).collect::<Vec<_>>(),
            "expert_intermediate_size": 1280, "shared_expert_intermediate_size": 1280,
            "modality_specific_expert_intermediate_size": 1280, "num_heads": 12
        }
    })
}

fn bytes(spec: &Magi2Spec) -> Result<(usize, usize, usize)> {
    let expected = magi2_preview_expected(spec)?;
    let mut sums = (expected.len(), 0, 0);
    for (dtype, shape, scope) in expected.values() {
        let n = shape.iter().product::<usize>() * dtype.bitsize() / 8;
        if *scope == TensorScope::Dormant {
            sums.2 += n;
        } else {
            sums.1 += n;
        }
    }
    Ok(sums)
}

/// Published index: 1371 tensors, `total_size` 228,107,858,176 bytes.
#[test]
fn preview_contract_matches_the_published_index_totals() -> Result<()> {
    let spec = Magi2Spec::parse(&preview_arch())?;
    assert_eq!((spec.heads, spec.kv_heads, spec.dense_ffn), (24, 24, 8192));
    let routed_bias = 36 * 12 * 256 * 4;
    assert_eq!(
        bytes(&spec)?,
        (1371, 228_107_858_176 - routed_bias, routed_bias)
    );
    let mut arch = preview_arch();
    arch["mm_layers"] = serde_json::json!([0, 1, 38]);
    let narrowed = Magi2Spec::parse(&arch)?;
    assert_ne!(bytes(&narrowed)?, bytes(&spec)?);
    let mut arch = preview_arch();
    arch["layer_activation_types"] = serde_json::json!({});
    assert!(Magi2Spec::parse(&arch).is_err());
    Ok(())
}

#[test]
#[ignore = "weights; FF_MAGI2_PREVIEW (preview checkpoint dir), FF_MAGI2_CONFIG (configs/magi2_preview.json)"]
fn preview_manifest_matches_the_published_checkpoint() -> Result<()> {
    let dir = std::env::var_os("FF_MAGI2_PREVIEW").context("FF_MAGI2_PREVIEW missing")?;
    let config = std::env::var_os("FF_MAGI2_CONFIG").context("FF_MAGI2_CONFIG missing")?;
    let spec = Magi2Spec::read(Path::new(&config))?;
    let manifest = crate::checkpoint::MappedCheckpoint::open(Path::new(&dir))?
        .magi2_preview_manifest(&spec)?;
    assert_eq!(manifest.entries.len(), 1371);
    assert_eq!(manifest.resident_bytes, 228_107_858_176 - 36 * 12 * 256 * 4);
    let layer0 = manifest.entries.values().filter(|e| e.layer == Some(0));
    assert_eq!(layer0.map(|e| e.bytes).sum::<usize>(), 682_503_480);
    Ok(())
}

#[test]
fn data_proxy_orders_tokens_coords_and_time() -> Result<()> {
    let latent: Vec<f32> = (0..12).map(|v| v as f32).collect();
    let s = sequence(&latent, [2, 1, 2, 3], 9, 4, 512)?;
    ensure!(
        s.video == [0.0, 6.0, 1.0, 7.0, 2.0, 8.0, 3.0, 9.0, 4.0, 10.0, 5.0, 11.0],
        "video tokens {:?}",
        s.video
    );
    ensure!(
        video_latent(&s.video, 2)? == latent,
        "video_latent is not the inverse"
    );
    ensure!(s.coords.len() == (6 + 9 + 4) * 9);
    ensure!(
        s.coords[5 * 9..6 * 9] == [0.0, 1.0, 2.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
        "last video coords {:?}",
        &s.coords[5 * 9..6 * 9]
    );
    ensure!(
        s.coords[(6 + 8) * 9..(6 + 9) * 9] == [8.0, 0.0, 0.0, 9.0, 1.0, 1.0, 2.0, 1.0, 1.0],
        "last audio coords {:?}",
        &s.coords[(6 + 8) * 9..(6 + 9) * 9]
    );
    ensure!(
        s.coords[(6 + 9) * 9..(6 + 10) * 9] == [-4.0, 0.0, 0.0, 4.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        "first text coords {:?}",
        &s.coords[(6 + 9) * 9..(6 + 10) * 9]
    );
    ensure!(
        s.time[..15].iter().all(|&t| t == 0.512) && s.time[15..].iter().all(|&t| t == 0.0),
        "time {:?}",
        s.time
    );
    Ok(())
}

#[test]
fn reference_rows_follow_the_text_at_time_offset_two() {
    let (coords, time) = reference_rows(1, [2, 3]);
    assert_eq!(coords.len(), 7 * 9);
    assert_eq!(coords[..9], [3.0, -1.0, -1.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
    assert_eq!(coords[9..18], [3.0, 0.0, 0.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
    assert_eq!(
        coords[6 * 9..],
        [3.0, 1.0, 2.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0]
    );
    assert!(time.len() == 7 && time.iter().all(|&t| t == 0.0));
}

#[test]
fn trilinear_align_corners_keeps_corners_and_averages_midpoints() -> Result<()> {
    let x: Vec<f32> = (0..8).map(|v| v as f32).collect();
    let y = trilinear_align_corners(&x, 1, [2, 2, 2], [3, 3, 3])?;
    let at = |t: usize, h: usize, w: usize| y[(t * 3 + h) * 3 + w];
    ensure!(
        at(0, 0, 0) == 0.0 && at(2, 2, 2) == 7.0 && at(2, 0, 2) == 5.0,
        "corners {y:?}"
    );
    ensure!(
        at(1, 1, 1) == 3.5 && at(0, 0, 1) == 0.5 && at(1, 0, 0) == 2.0,
        "midpoints {y:?}"
    );
    let sigma = zero_snr_sigma(220)?;
    ensure!(
        sigma > 0.0 && sigma < 1.0 && zero_snr_sigma(999)? == 0.0,
        "zero-SNR sigma {sigma}"
    );
    Ok(())
}

#[test]
fn special_row_is_the_rounded_mean_of_the_figure_rows() -> Result<()> {
    let hidden: Vec<half::bf16> = [1.0f32, 2.0, 3.0, 5.0, 7.0, 1.0 / 3.0]
        .iter()
        .map(|&v| half::bf16::from_f32(v))
        .collect();
    let row = special_row(&hidden, 2, &[0, 2])?;
    let third = half::bf16::from_f32(1.0 / 3.0).to_f32();
    ensure!(
        row == [4.0, half::bf16::from_f32((2.0 + third) / 2.0).to_f32()],
        "{row:?}"
    );
    ensure!(special_row(&hidden, 2, &[])? == [0.0, 0.0]);
    ensure!(
        special_row(&hidden, 2, &[3]).is_err(),
        "row outside the tokens accepted"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn text_encoder_capacity_meets_the_q38_binding_minimum() -> Result<()> {
    let minimum = crate::backend::cuda::engine::MIN_CAPACITY;
    for rows in [1, minimum - 1, minimum, MAX_TEXT_TOKENS] {
        ensure!(
            text_encoder_capacity(rows) == rows.max(minimum),
            "{rows} tokens bind capacity {}",
            text_encoder_capacity(rows)
        );
    }
    Ok(())
}
