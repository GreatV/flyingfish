use super::super::*;

#[test]
fn optional_bf16_tensor_returns_none_when_absent_and_errors_when_corrupt() -> Result<()> {
    use crate::format::checkpoint::MappedCheckpoint;
    use safetensors::tensor::TensorView;
    use safetensors::{Dtype, serialize};

    let dir = crate::test_support::TempDir::new("glm-mtp-optional-bf16")?;
    let write_model = |tensors: Vec<(&str, TensorView<'_>)>| -> Result<MappedCheckpoint> {
        let bytes = serialize(tensors, None)?;
        std::fs::write(dir.path().join("model.safetensors"), bytes)?;
        let ckpt = MappedCheckpoint::open_component(dir.path(), "model")?;
        ckpt.typed_headers()?;
        Ok(ckpt)
    };

    let present_bytes = bf16::from_f32(1.5).to_le_bytes();
    let absent = write_model(vec![(
        "other.weight",
        TensorView::new(Dtype::BF16, vec![1], &present_bytes)?,
    )])?;
    assert!(load::load_optional_bf16(&absent, "lm_head.weight")?.is_none());

    let valid = write_model(vec![(
        "lm_head.weight",
        TensorView::new(Dtype::BF16, vec![1], &present_bytes)?,
    )])?;
    assert_eq!(
        load::load_optional_bf16(&valid, "lm_head.weight")?,
        Some(vec![bf16::from_f32(1.5)])
    );

    let wrong_dtype_bytes = 1.5f32.to_le_bytes();
    let wrong_dtype = write_model(vec![(
        "lm_head.weight",
        TensorView::new(Dtype::F32, vec![1], &wrong_dtype_bytes)?,
    )])?;
    let err = load::load_optional_bf16(&wrong_dtype, "lm_head.weight")
        .unwrap_err()
        .to_string();
    assert!(err.contains("lm_head.weight"), "missing tensor name: {err}");

    let nan_bytes = bf16::NAN.to_le_bytes();
    let non_finite = write_model(vec![(
        "lm_head.weight",
        TensorView::new(Dtype::BF16, vec![1], &nan_bytes)?,
    )])?;
    let err = load::load_optional_bf16(&non_finite, "lm_head.weight")
        .unwrap_err()
        .to_string();
    assert!(err.contains("lm_head.weight"), "missing tensor name: {err}");
    Ok(())
}

/// A state's five device arrays, read back to the host.
struct DsaStateHost {
    latent: Vec<bf16>,
    packed: Vec<bf16>,
    pool_keys: Vec<bf16>,
    token_ids: Vec<i32>,
    pool_ids: Vec<i32>,
}

/// A row passes when its difference from the reference row is at most one percent of the
/// reference row's norm plus 1e-3.
const ROW_TOLERANCE: f64 = 1e-2;
const ROW_FLOOR: f64 = 1e-3;

/// Position of a BF16 value on the ordered scale of BF16 values.
fn order(value: bf16) -> u16 {
    let bits = value.to_bits();
    if bits & 0x8000 == 0 {
        bits | 0x8000
    } else {
        !bits
    }
}

#[derive(Default)]
struct Rows {
    differing: usize,
    non_finite: usize,
    worst_ratio: f64,
    farthest: u16,
}

/// The candidate's values against the reference's, row by row: `width` values from `column`
/// in every row of `pitch` values.
fn compare(
    candidate: &[bf16],
    reference: &[bf16],
    pitch: usize,
    column: usize,
    width: usize,
) -> Rows {
    let mut rows = Rows::default();
    for (candidate, reference) in candidate
        .chunks_exact(pitch)
        .zip(reference.chunks_exact(pitch))
    {
        let (candidate, reference) = (
            &candidate[column..column + width],
            &reference[column..column + width],
        );
        let mut difference2 = 0.0;
        let mut norm2 = 0.0;
        for (&candidate, &reference) in candidate.iter().zip(reference) {
            difference2 += f64::from(candidate.to_f32() - reference.to_f32()).powi(2);
            norm2 += f64::from(reference.to_f32()).powi(2);
            rows.farthest = rows
                .farthest
                .max(order(candidate).abs_diff(order(reference)));
            rows.differing += usize::from(candidate.to_bits() != reference.to_bits());
            rows.non_finite += usize::from(!candidate.is_finite());
        }
        let ratio = difference2.sqrt() / (ROW_TOLERANCE * norm2.sqrt() + ROW_FLOOR);
        rows.worst_ratio = rows.worst_ratio.max(ratio);
    }
    rows
}

#[test]
#[ignore = "GPU GLM Layer 45; FF_Q38_GPU_WINDOW=granted, FF_GLM_MODEL"]
fn prefill_rows_match_the_per_token_path_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let model_dir =
        std::path::PathBuf::from(std::env::var_os("FF_GLM_MODEL").context("FF_GLM_MODEL missing")?);
    let spec = crate::model_spec::ModelSpec::read(&model_dir)?;
    let device = Device::new(0)?;
    unsafe {
        device.ctx.disable_event_tracking();
    }
    let ops = crate::backend::gpu::ops::common::Ops::new(&device.ctx)?;
    let closure = std::rc::Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
        false,
        "glm_mtp_rows".into(),
    ));
    let blas = Blas::new(&device, &ops, &std::env::temp_dir(), closure)?;
    const CAPACITY: usize = 512;
    const ROWS: usize = 64;
    const POSITIONS: usize = 96;
    let route = crate::backend::gpu::ops::moe::route::RouteHandles::new(&device.stream)?;
    let mut runtime =
        GlmMtpRuntime::load(&model_dir, &device, &route, true, CAPACITY, &spec, ROWS)?;
    let embedding = runtime
        ._standalone_embed
        .take()
        .context("standalone embedding missing")?;
    let head = runtime
        .standalone_head
        .take()
        .context("standalone head missing")?;
    let shared = GlmMtpShared {
        blas: &blas,
        embedding: &embedding,
        head: &head,
    };
    let hidden_dim = GlmMtpKvRows::HIDDEN;
    let ids: Vec<u32> = (0..=POSITIONS)
        .map(|i| ((i * 7919 + 13) % spec.vocab as usize) as u32)
        .collect();
    let hidden_host: Vec<bf16> = (0..POSITIONS * hidden_dim)
        .map(|i| {
            bf16::from_f32(((i.wrapping_mul(2_654_435_761) >> 7) % 2001) as f32 / 1000.0 - 1.0)
        })
        .collect();
    let hidden = device.stream.clone_htod(&hidden_host)?;
    let stream = device.stream.clone();
    let dsa_spec = DsaSpec::glm53();
    let mut per_token = DsaState::new(dsa_spec, CAPACITY as u32, &stream)?;
    let mut one_row = DsaState::new(dsa_spec, CAPACITY as u32, &stream)?;
    let mut batched = DsaState::new(dsa_spec, CAPACITY as u32, &stream)?;
    for pos in 0..POSITIONS {
        runtime.commit_kv_device(ids[pos + 1], &hidden, pos, shared, &mut per_token, pos)?;
    }
    for (state, rows) in [(&mut one_row, 1), (&mut batched, ROWS)] {
        let mut done = 0;
        while done < POSITIONS {
            let count = rows.min(POSITIONS - done);
            runtime.write_kv_rows(
                state,
                done,
                &ids[done + 1..done + 1 + count],
                &hidden.slice(done * hidden_dim..(done + count) * hidden_dim),
                shared,
            )?;
            done += count;
        }
    }
    let read = |state: &DsaState| -> Result<DsaStateHost> {
        Ok(DsaStateHost {
            latent: stream.clone_dtoh(&state.latent)?,
            packed: stream.clone_dtoh(&state.packed)?,
            pool_keys: stream.clone_dtoh(&state.pool_keys)?,
            token_ids: stream.clone_dtoh(&state.token_ids)?,
            pool_ids: stream.clone_dtoh(&state.pool_ids)?,
        })
    };
    let reference = read(&per_token)?;
    let single = read(&one_row)?;
    let wide = read(&batched)?;
    let unequal = |candidate: &[bf16], reference: &[bf16]| {
        candidate
            .iter()
            .zip(reference)
            .filter(|(candidate, reference)| candidate.to_bits() != reference.to_bits())
            .count()
    };
    let single_latent = unequal(&single.latent, &reference.latent);
    let single_packed = unequal(&single.packed, &reference.packed);
    let single_pool = unequal(&single.pool_keys, &reference.pool_keys);
    ensure!(
        single_latent + single_packed + single_pool == 0
            && single.token_ids == reference.token_ids
            && single.pool_ids == reference.pool_ids,
        "DEFECT a one-row batch differs from the per-token path: latent {single_latent} packed {single_packed} pool keys {single_pool} token ids {} pool ids {}",
        unequal_i32(&single.token_ids, &reference.token_ids),
        unequal_i32(&single.pool_ids, &reference.pool_ids)
    );
    let (latent_width, index_width, packed_width) = (
        GlmMtpKvRows::LATENT,
        GlmMtpKvRows::INDEX,
        GlmMtpKvRows::PACKED,
    );
    let latent = compare(
        &wide.latent,
        &reference.latent,
        latent_width,
        0,
        latent_width,
    );
    let index_k = compare(
        &wide.packed,
        &reference.packed,
        packed_width,
        0,
        index_width,
    );
    let index_g = compare(
        &wide.packed,
        &reference.packed,
        packed_width,
        index_width,
        index_width,
    );
    let pool = compare(
        &wide.pool_keys,
        &reference.pool_keys,
        index_width,
        0,
        index_width,
    );
    let non_finite = latent.non_finite + index_k.non_finite + index_g.non_finite + pool.non_finite;
    ensure!(
        non_finite == 0,
        "non-finite value in the batched state: {non_finite}"
    );
    ensure!(
        wide.token_ids == reference.token_ids && wide.pool_ids == reference.pool_ids,
        "DEFECT the batched state's token ids {} and pool ids {} differ from the per-token path",
        unequal_i32(&wide.token_ids, &reference.token_ids),
        unequal_i32(&wide.pool_ids, &reference.pool_ids)
    );
    let (latent_ratio, index_k_ratio, index_g_ratio, pool_ratio) = (
        latent.worst_ratio,
        index_k.worst_ratio,
        index_g.worst_ratio,
        pool.worst_ratio,
    );
    ensure!(
        latent_ratio <= 1.0 && index_k_ratio <= 1.0 && index_g_ratio <= 1.0 && pool_ratio <= 1.0,
        "DEFECT a {ROWS}-row batch against the per-token path, at the row tolerance: latent {latent_ratio:.3} index k {index_k_ratio:.3} index g {index_g_ratio:.3} pool keys {pool_ratio:.3}"
    );
    println!(
        "PASS glm_mtp_prefill_rows positions={POSITIONS} rows={ROWS} one_row_equal=1 ratio latent={latent_ratio:.4} index_k={index_k_ratio:.4} index_g={index_g_ratio:.4} pool_keys={pool_ratio:.4} farthest_ulp latent={} index_k={} index_g={} pool_keys={} differing latent={} index_k={} index_g={} pool_keys={}",
        latent.farthest,
        index_k.farthest,
        index_g.farthest,
        pool.farthest,
        latent.differing,
        index_k.differing,
        index_g.differing,
        pool.differing
    );
    Ok(())
}

fn unequal_i32(candidate: &[i32], reference: &[i32]) -> usize {
    candidate
        .iter()
        .zip(reference)
        .filter(|(candidate, reference)| candidate != reference)
        .count()
}
