//! MiniMax-H3 FL2VA transformer execution, and the MiniMax-H3-Image transformer.
use crate::backend::cuda::Device;
use crate::backend::cuda::engine::closure::Closure;
#[cfg(test)]
use crate::backend::cuda::engine::contracts::Tensor;
#[cfg(test)]
use crate::backend::cuda::engine::contracts::TensorMut;
#[cfg(test)]
use crate::backend::cuda::engine::cubin;
#[cfg(test)]
use crate::backend::cuda::ops::attention::flash::Flash;
use crate::backend::cuda::ops::blas::Blas;
use crate::backend::cuda::ops::common as ops;
#[cfg(test)]
use crate::backend::cuda::ops::common::flat;
#[cfg(all(test, feature = "cuda"))]
use crate::backend::cuda::ops::linear::LinearBiasMode;
#[cfg(test)]
use crate::backend::cuda::weights::disk_read::dense_supply_workers;
#[cfg(test)]
use crate::backend::cuda::weights::disk_read::plant_reader_calibration;
#[cfg(test)]
use crate::backend::cuda::weights::disk_read::plant_stage_bound;
#[cfg(test)]
use crate::backend::gpu::CudaSlice;
#[cfg(test)]
use crate::backend::gpu::CudaStream;
#[cfg(test)]
use crate::backend::gpu::DevicePtr;
#[cfg(test)]
use crate::backend::gpu::LaunchConfig;
#[cfg(test)]
use crate::backend::gpu::PushKernelArg;
#[cfg(test)]
use crate::experts::disk::AlignedBytes;
#[cfg(test)]
use crate::format::checkpoint::TensorEntry;
#[cfg(test)]
use crate::format::checkpoint::TensorManifest;
#[cfg(all(test, feature = "cuda"))]
use crate::format::gguf::GgmlType;
#[cfg(test)]
use crate::models::minimax_h3::AdalnPlan;
#[cfg(test)]
use crate::models::minimax_h3::H3Spec;
#[cfg(test)]
use crate::models::minimax_h3::LinearStorage;
#[cfg(test)]
use crate::models::minimax_h3::MODALITIES;
#[cfg(test)]
use crate::models::minimax_h3::adaln_pair_offset;
#[cfg(test)]
use crate::models::minimax_h3::adaln_tags;
#[cfg(test)]
use crate::models::minimax_h3::image_row_plan;
#[cfg(test)]
use anyhow::Context;
#[cfg(test)]
use anyhow::bail;
use anyhow::{Result, ensure};
#[cfg(test)]
use half::bf16;
#[cfg(test)]
use safetensors::Dtype;
#[cfg(test)]
use std::sync::Arc;
#[cfg(test)]
use std::{collections::BTreeMap, path::PathBuf};
use std::{path::Path, rc::Rc};

#[cfg(feature = "cuda")]
#[path = "engine_minimax_h3_cuda.rs"]
mod platform;
#[cfg(feature = "rocm")]
#[path = "engine_minimax_h3_rocm.rs"]
mod platform;

#[path = "engine_minimax_h3_budget_fill.rs"]
mod budget_fill;
#[path = "engine_minimax_h3_launch.rs"]
mod launch;
#[path = "engine_minimax_h3_placement.rs"]
mod placement;
#[path = "engine_minimax_h3_runtime.rs"]
mod runtime;
#[path = "engine_minimax_h3_storage.rs"]
mod storage;

#[cfg(test)]
pub(super) use budget_fill::ResidentRingPlan;
#[cfg(all(test, feature = "cuda"))]
use budget_fill::weight_fill_cast;
pub(crate) use budget_fill::{
    DenseTier, FillCast, FillCheck, H3Budget, OwnedRead, PendingFill, prefer_hyperflow_bf16,
};
#[cfg(test)]
use budget_fill::{
    DirectRead, FillSchedule, FillThread, LIVE_FILL_BOUNCE_BYTES, ResidentChunk,
    bf16_preferred_for_device, build_resident_chunks, derive_resident_ring,
    dest_bytes_for_src_chunk, execute_resident_ring, resident_ring_floor_bytes_for, run_fill_batch,
    runtime_half_finite, schedule_fill, upload_runtime_half,
};
use budget_fill::{Element, EntryReader, FillBounce, fill_bounce_bound, fill_element_dtype};
pub(super) use budget_fill::{
    ResidentRingRequest, ResidentRingSpec, live_fill_bounce_bytes, plan_resident_ring,
    resident_raw_finite, resident_ring_floor_bytes, run_resident_ring,
};
pub(crate) use launch::{BlockContext, BlockKernels};
#[cfg(test)]
pub(crate) use launch::{BlockWork, Conditioning, Modulation, block_forward};
#[cfg(test)]
use launch::{
    Fp16StoreTracker, GatedAddRms, HEAD_NORM_THREADS, HIDDEN_NORM_THREADS, HeadRows, ModulateRows,
    NormRows, cast_rows, check_fp16_fault_words, ffn_forward, launch_extents, projection,
    projection_bias, stored_ptrs,
};
#[cfg(all(test, feature = "cuda"))]
use launch::{QK_ROPE_THREADS, QK_ROPE_WARPS};
use launch::{bind_low_precision, pointer, rows_view};
pub(crate) use placement::Placement;
pub(super) use placement::choose_single_video_dit;
use placement::{
    PlacementFacts, VideoPlacementChooser, stored_allocation_bytes, stored_allocation_granularity,
};
#[cfg(test)]
use placement::{
    VectorArenaLayout, dense_ring_requests, dense_sizing, place_layers, place_projection,
    plan_dense_layers, require_resident_norms, resident_block_names, stored_allocation_costs,
};
pub(super) use platform::{
    Fp16StoreBatch, capture_graph, finish_fp16_store_at, open_blas, prepare_fp16_store_at,
};
#[cfg(all(test, feature = "cuda"))]
use runtime::check_qualify_views;
pub(super) use runtime::image_sample_with_device;
pub(crate) use runtime::{
    Conditioner, ConditionerInput, ConditionerPrompt, Dit, ImageDit, conditioner_embeds,
    conditioner_rope, draw_normals, embedding_rows, generate_hyperflow, image_runs,
};
#[cfg(test)]
pub(crate) use runtime::{ImageSampleTrace, ImageStepInputs, StepInputs, image_sample_trace};
#[cfg(test)]
use runtime::{Matrix, MatrixViews, SampleTrace, TEXT_ROLES, matrix_shapes, validate_step_indices};
pub use runtime::{generate, image_sample};
#[cfg(all(test, feature = "cuda"))]
use storage::GgufFp16Check;
pub(crate) use storage::{AdalnTable, Source};
#[cfg(test)]
use storage::{
    BlockLinear, FF_IN, FF_OUT, FFN_CHUNK_ROWS, FfnBlockProfile, LINEAR_ROLES, MatrixLayout, OUT,
    Q, QUALIFIED_ROLES, ffn_chunk, ffn_projection_family, matrix, matrix_layout,
    qualification_plan_family, vector,
};
#[cfg(test)]
pub(crate) use storage::{BlockWeights, FfnPlan, FfnStorage};

#[path = "engine_minimax_h3_audio.rs"]
mod audio;

#[path = "engine_minimax_h3_pipeline.rs"]
mod pipeline;

#[cfg(feature = "cuda")]
pub use pipeline::VideoSession;
pub use pipeline::{ImageSession, image_latents};

#[path = "engine_minimax_h3_vae.rs"]
mod vae;

pub(super) fn image_decode_with_device(
    (device, blas, budget): (&Device, &mut Blas, &mut H3Budget),
    model: &Path,
    extent: [usize; 2],
    normalized: &[f32],
) -> Result<Vec<f32>> {
    ensure!(
        normalized.iter().all(|v| v.is_finite()),
        "image VAE input is nonfinite"
    );
    let input = device.stream.clone_htod(normalized)?;
    budget.charge_device("image_decode_input", std::mem::size_of_val(normalized))?;
    let rgb = vae::decode_image_device(device, blas, model, &input, extent, budget)?;
    let output = device.stream.clone_dtoh(&rgb)?;
    ensure!(
        output.iter().all(|v| v.is_finite()),
        "image VAE output is nonfinite"
    );
    Ok(output)
}

/// Decode normalized F32 NCHW image latents to F32 RGB HWC before clamp and quantization.
pub fn image_decode(
    model: &Path,
    (ordinal, runtime): (usize, &Path),
    extent: [usize; 2],
    normalized: &[f32],
) -> Result<Vec<f32>> {
    let device = Device::new(ordinal)?;
    let ops = ops::Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let mut blas = open_blas(
        &device,
        &ops,
        runtime,
        Rc::new(Closure::new(true, "image VAE".into())),
    )?;
    let mut budget = H3Budget::sample(&device)?;
    image_decode_with_device((&device, &mut blas, &mut budget), model, extent, normalized)
}

pub(super) fn image_encode_with_device(
    (device, blas, budget): (&Device, &Blas, &mut H3Budget),
    model: &Path,
    extent: [usize; 2],
    rgb: &[f32],
    epsilon: &[f32],
) -> Result<(Vec<f32>, [usize; 2])> {
    ensure!(
        rgb.iter()
            .all(|v| v.is_finite() && (0.0..=255.0).contains(v)),
        "image VAE RGB outside [0,255]"
    );
    ensure!(
        epsilon.iter().all(|v| v.is_finite()),
        "image VAE posterior noise is nonfinite"
    );
    let pixels = device.stream.clone_htod(rgb)?;
    let noise = device.stream.clone_htod(epsilon)?;
    budget.charge_device(
        "image_encode_inputs",
        std::mem::size_of_val(rgb) + std::mem::size_of_val(epsilon),
    )?;
    let (latents, shape) =
        vae::encode_image_device(device, blas, model, &pixels, extent, &noise, budget)?;
    let output = device.stream.clone_dtoh(&latents)?;
    ensure!(
        output.iter().all(|v| v.is_finite()),
        "image VAE encoder output is nonfinite"
    );
    Ok((output, shape))
}

/// F32 RGB HWC in [0,255] and caller posterior noise to normalized F32 NCHW latents and their spatial extent.
pub fn image_encode(
    model: &Path,
    (ordinal, runtime): (usize, &Path),
    extent: [usize; 2],
    rgb: &[f32],
    epsilon: &[f32],
) -> Result<(Vec<f32>, [usize; 2])> {
    let device = Device::new(ordinal)?;
    let ops = ops::Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let blas = open_blas(
        &device,
        &ops,
        runtime,
        Rc::new(Closure::new(true, "image VAE encoder".into())),
    )?;
    let mut budget = H3Budget::sample(&device)?;
    image_encode_with_device((&device, &blas, &mut budget), model, extent, rgb, epsilon)
}

#[cfg(test)]
#[test]
fn sm75_fp16_store_batch_catches_mid_step_sticky_fault_and_unwinds() -> Result<()> {
    let mut tracker = Fp16StoreTracker::default();
    assert!(!tracker.is_active());
    tracker.begin(0x100)?;
    assert!(tracker.is_active());
    // Cross-stream begin or check inside an active batch must fail without altering depth.
    assert!(tracker.begin(0x200).is_err());
    assert!(tracker.check_stream(0x200).is_err());
    assert!(tracker.finish_keys(0x200).is_err());
    assert!(tracker.is_active());
    // Repeated launches on the same module arm once per step.
    assert!(tracker.arm_key(1, "norm"));
    assert!(tracker.arm_key(2, "act"));
    assert!(tracker.arm_key(3, "modulate"));
    for _ in 0..400 {
        assert!(!tracker.arm_key(1, "norm"));
        assert!(!tracker.arm_key(2, "act"));
    }
    // Nested inner scope on the same stream does not flush prematurely.
    tracker.begin(0x100)?;
    assert!(tracker.finish_keys(0x100)?.is_none());
    assert!(tracker.is_active());
    let drained = tracker
        .finish_keys(0x100)?
        .context("outer batch must drain")?;
    assert_eq!(drained.len(), 3);
    assert!(!tracker.is_active());
    // Clean step passes; sticky mid-step fault on `act` is caught at step end.
    check_fp16_fault_words(
        "image_step",
        &[("norm", [0; 4]), ("act", [0; 4]), ("modulate", [0; 4])],
    )?;
    let err = check_fp16_fault_words(
        "image_step",
        &[
            ("norm", [0; 4]),
            ("act", 1u32.to_le_bytes()),
            ("modulate", [0; 4]),
        ],
    )
    .expect_err("sticky mid-step fault must fail batch check");
    assert!(err.to_string().contains("image_step (act)"));
    // Early drop unwind clears active state and stream binding cleanly.
    tracker.begin(0x100)?;
    assert!(tracker.arm_key(1, "norm"));
    tracker.unwind();
    assert!(!tracker.is_active());
    assert!(tracker.armed.is_empty());
    tracker.begin(0x200)?;
    tracker.unwind();
    Ok(())
}

#[cfg(test)]
#[test]
fn step_index_validation_rejects_mismatched_extents() -> Result<()> {
    validate_step_indices(&[vec![0, 1], vec![1, 0]], &[vec![0, 0], vec![1, 1]], 2)?;
    assert!(validate_step_indices(&[vec![0, 1]], &[vec![0, 0], vec![1, 1]], 2).is_err());
    assert!(validate_step_indices(&[vec![0]], &[vec![0, 0]], 2).is_err());
    assert!(validate_step_indices(&[vec![0, 1]], &[vec![0]], 2).is_err());
    Ok(())
}

#[cfg(test)]
#[path = "engine_minimax_h3_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "engine_minimax_h3_direct_batch_tests.rs"]
mod h3_direct_batch_tests;
