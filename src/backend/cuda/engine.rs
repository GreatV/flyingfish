use super::{copy, flash::Flash};
#[cfg(all(test, feature = "cuda"))]
use crate::backend::Logits;
#[cfg(feature = "cuda")]
use crate::prefix_state::PrefixIdentity;
use crate::{
    backend::{
        Head, Settings, SpecBudget, Target, TreeBuilder,
        cuda::{
            Device,
            blas::Blas,
            decode::Attention,
            ops::{Ops, flat, grid},
            verification::Shape,
            weights::{WeightCatalog, Weights},
        },
        gpu::{
            CudaContext, CudaGraph, CudaSlice, CudaStream, DevicePtrMut, PinnedHostSlice,
            PushKernelArg,
        },
    },
    config::Config,
    prefix_state::{PrefixLastInputKind, PrefixLogitsCache},
    trace::Trace,
};
use anyhow::{Context, Result, ensure};
#[cfg(feature = "cuda")]
use cudarc::driver::sys;
use half::bf16;
use std::{
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
    time::Instant,
};

#[path = "engine_capture.rs"]
mod capture;
#[path = "engine_dispatch.rs"]
mod dispatch;
#[path = "engine_state.rs"]
mod engine_state;
#[cfg_attr(feature = "cuda", path = "engine_cuda.rs")]
#[cfg_attr(feature = "rocm", path = "engine_hip.rs")]
mod platform;
#[path = "engine_prefix_cache.rs"]
mod prefix_cache;

#[cfg(test)]
use capture::CaptureFault;
use capture::Graph;
pub(super) use dispatch::bucketed_prefill_rows;
#[cfg(feature = "rocm")]
pub(super) use dispatch::spec_workspace_rows;
#[cfg(test)]
use dispatch::{LoadDispatch, load_dispatch};
use dispatch::{SetupMode, media_feature_values, trace_value};
pub(crate) use engine_state::Work;
use engine_state::{HiddenCapture, Spec};
#[cfg(all(test, feature = "cuda"))]
use engine_state::{SpecPhase, finite_sample_words, snapshot_attention_kv};
#[cfg(feature = "cuda")]
use prefix_cache::text_rope_context_sha256;
#[cfg(feature = "cuda")]
pub use prefix_cache::{TextPrefixRestoreIntent, TextPrefixSaveOutput, TextPrefixSaveRequest};
#[cfg(feature = "cuda")]
pub(super) use prefix_cache::{dtoh_pinned_chunks, htod_pinned_chunks};

#[path = "engine_audio.rs"]
pub(super) mod audio_runtime;

#[path = "engine_deepseek.rs"]
pub(crate) mod deepseek;

#[cfg(feature = "cuda")]
#[path = "engine_diffusion.rs"]
mod diffusion;

#[cfg(all(test, feature = "cuda"))]
pub(crate) use self::diffusion::{
    DISK_MARK, HOST_MARK, TieredCall, canvas_window as diffusion_canvas_window,
    commit_window as diffusion_commit_window, contribute_tiered,
};

#[cfg(feature = "cuda")]
#[path = "engine_haru.rs"]
pub mod haru;

#[path = "engine_minimax_h3.rs"]
pub mod minimax_h3;

#[path = "engine_moe.rs"]
pub(super) mod moe;

#[path = "engine_mtp.rs"]
#[cfg(feature = "cuda")]
mod mtp;

#[path = "engine_mtp_generate.rs"]
#[cfg(feature = "cuda")]
mod mtp_generate;

#[cfg(test)]
#[path = "engine_mtp_launch_tests.rs"]
#[cfg(feature = "cuda")]
mod mtp_launch_tests;

#[path = "engine_qwen.rs"]
mod qwen;

#[cfg(feature = "cuda")]
pub(crate) use qwen::MIN_CAPACITY;

#[path = "engine_recurrent.rs"]
mod recurrent;

#[path = "engine_vision.rs"]
pub mod vision_runtime;

#[cfg(test)]
pub(crate) use super::state::Kv;

pub struct Engine {
    qwen_device_prefix: bool,
    #[cfg(test)]
    capture_fail_after_layer: Option<(usize, usize)>,
    #[cfg(test)]
    capture_fail_stage: Option<CaptureFault>,
    #[cfg(test)]
    flint_window_capture: Option<(Vec<usize>, Vec<usize>, PathBuf)>,
    forward_rows: std::collections::BTreeSet<usize>,
    graphs: Vec<Graph>,
    closure: Rc<super::closure::Closure>,
    graph: Option<CudaGraph>,
    poisoned: bool,
    spec_budget: SpecBudget,
    spec_graph: bool,
    tree_builder: TreeBuilder,
    compare_builders: bool,
    profile_rounds: bool,
    runtime: PathBuf,
    spec: Option<Spec>,
    hidden_capture: Option<HiddenCapture>,
    qwen: Option<qwen::Runtime>,
    recurrent: Option<recurrent::Runtime>,
    #[cfg(feature = "cuda")]
    diffusion: Option<diffusion::Runtime>,
    deepseek_mixer: Option<deepseek::DeepseekMixer>,
    deepseek_ffn: Option<deepseek::DeepseekFfn>,
    deepseek_engram: Option<deepseek::DeepseekEngram>,
    hc: Option<super::hc::HcRuntime>,
    glm_dsa: Option<qwen::GlmDsaOutputs>,
    moe: Option<moe::Decode>,
    moe_slots: Option<moe::Slots>,
    moe_prefill: Option<moe::Prefill>,
    #[cfg(test)]
    moe_test_ffn: Option<super::linear::BoundFfn>,
    #[cfg(test)]
    flint_legacy_overflow_prefill: bool,
    flint_frozen_decode_length: bool,
    #[cfg(feature = "cuda")]
    mtp: Option<mtp::Chain>,
    #[cfg(feature = "cuda")]
    mtp_state: Option<super::state::StateStore>,
    #[cfg(feature = "cuda")]
    mtp_epoch: u64,
    images: Option<vision_runtime::EncodedImages>,
    weights: Weights,
    catalog: Option<WeightCatalog>,
    #[cfg(feature = "cuda")]
    dense_graphs: Vec<CudaGraph>,
    state: super::state::StateStore,
    capture_checkpoint: Option<super::state::StateCheckpoint>,
    work: Work,
    ops: Ops,
    blas: Blas,
    flash: Option<Flash>,
    decode: Option<Attention>,
    logits_f32: Option<CudaSlice<f32>>,
    device: Device,
    config: Config,
    model_spec: crate::model_spec::ModelSpec,
    capacity: usize,
    chunk: usize,
    workspace_rows: usize,
    pub(crate) trace_layer: usize,
    position: usize,
    #[cfg(feature = "cuda")]
    prefix_identity: Option<PrefixIdentity>,
    #[cfg(feature = "cuda")]
    prefix_identity_load_ms: f64,
    logits_cache: PrefixLogitsCache,
    committed_prefix_ids: Vec<u32>,
    pending_token: Option<u32>,
    resident_ids_len: usize,
    last_input_kind: Option<PrefixLastInputKind>,
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) diffusion_single_step: bool,
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) diffusion_forced_draws: Option<(&'static [i32], &'static [i32])>,
}

#[cfg(test)]
#[test]
fn glm_dispatch_selects_the_hybrid_runtime() -> Result<()> {
    assert!(matches!(
        load_dispatch(crate::model_spec::Architecture::Glm5Next)?,
        LoadDispatch::Qwen
    ));
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
#[path = "engine_tests.rs"]
mod tests;

#[cfg(all(test, feature = "cuda"))]
#[path = "n1_layer_cells_tests.rs"]
mod n1_layer_cells_tests;

#[cfg(all(test, feature = "rocm"))]
#[test]
#[ignore = "requires GPU lease, FF_ARGMAX_MODEL and FLYINGFISH_RUNTIME_DIR"]
fn hip_engine_capture_gpu() -> Result<()> {
    ensure!(
        std::env::var("FF_DENSE_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let model = PathBuf::from(std::env::var("FF_ARGMAX_MODEL")?);
    let settings = Settings {
        tree_builder: crate::backend::TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: true,
        draft_model: None,
        runtime_dir: Some(std::env::var("FLYINGFISH_RUNTIME_DIR")?.into()),
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::kv::KvFormat::Bf16,
    };
    drop(Engine::calibrate(
        &model,
        0,
        256,
        Some(33),
        settings.clone(),
    )?);
    for (stage, layer) in [
        (None, None),
        (Some(CaptureFault::Begin), None),
        (Some(CaptureFault::End), None),
        (Some(CaptureFault::Instantiate), None),
        (None, Some((3, 1))),
        (None, Some((3, 2))),
    ] {
        let mut engine = Engine::load(&model, 0, 256, Some(33), settings.clone())?;
        let ids: Vec<_> = (0..17).map(|i| ((i * 269 + 23) % 130560) as u32).collect();
        engine.prefill(&ids, None)?;
        let s = engine.device.stream.clone();
        let snapshot = |engine: &Engine| -> Result<_> {
            let mut kv = Vec::new();
            for layer in &engine.state.kv {
                kv.extend(s.clone_dtoh(&layer.k)?);
                kv.extend(s.clone_dtoh(&layer.v)?);
            }
            Ok((
                kv,
                s.clone_dtoh(&engine.work.token)?,
                s.clone_dtoh(&engine.work.position)?,
                s.clone_dtoh(&engine.work.length)?,
            ))
        };
        let before = snapshot(&engine)?;
        engine.graph = None;
        engine.closure = Rc::new(super::closure::Closure::new(false, "calibrate".into()));
        engine.initialize_hip(&model, None)?;
        engine.capture_fail_stage = stage;
        engine.capture_fail_after_layer = layer;
        let result = engine.capture();
        ensure!(
            snapshot(&engine)? == before
                && engine.position == 17
                && engine.committed_prefix_ids == ids,
            "HIP capture failed to restore KV/token/position/length"
        );
        if stage.is_some() || layer.is_some() {
            ensure!(
                result.is_err() && engine.graph.is_none() && engine.poisoned,
                "injected capture fault did not poison/dispose"
            );
            ensure!(
                engine.decode(false, None).is_err(),
                "poisoned engine decoded"
            );
        } else {
            result?;
            ensure!(
                engine.graph.is_some() && !engine.poisoned,
                "successful capture did not publish graph"
            );
        }
        engine.capture_fail_stage = None;
        engine.capture_fail_after_layer = None;
        engine.reset()?;
        ensure!(
            !engine.poisoned && engine.position == 0,
            "capture failure reset did not recover"
        );
        engine.closure.ready(Instant::now())?;
        engine.prefill(&ids, None)?;
        engine.decode(false, None)?;
        println!(
            "HIP_CAPTURE_TRANSACTION stage={stage:?} layer={layer:?} exact_restore=true reset_eager_recovery=true PASS"
        );
    }
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires a full-model GPU window and FF_Q38_MODEL/FLYINGFISH_RUNTIME_DIR"]
fn q38_engine_capture_gpu() -> Result<()> {
    use crate::backend::{Input, Mask, Step};
    ensure!(
        std::env::var("FF_Q38_FULL_MODEL_WINDOW").as_deref() == Ok("granted"),
        "full-model GPU window not acknowledged"
    );
    let dir = PathBuf::from(std::env::var_os("FF_Q38_MODEL").context("FF_Q38_MODEL missing")?);
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("runtime directory missing")?,
    );
    let settings = Settings {
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: false,
        draft_model: None,
        runtime_dir: Some(runtime),
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::kv::KvFormat::Bf16,
    };
    // Calibration/setup returns Frozen before production graph capture for a fixed plan.
    let image_fixture = std::env::var_os("FF_Q38_IMAGE_CAPTURE_FIXTURE");
    let capacity = if image_fixture.is_some() { 128 } else { 1312 };
    let chunk = if image_fixture.is_some() { 9 } else { 8 };
    let mut engine = Engine::load_kind(&dir, 0, capacity, Some(chunk), settings, true)?;
    ensure!(engine.qwen.is_some(), "G7 fixture requires Q38");
    let s = engine.device.stream.clone();
    engine.reset()?;
    let ids = if let Some(path) = image_fixture.as_ref() {
        use safetensors::{Dtype, SafeTensors};
        let data = std::fs::read(path)?;
        let tensors = SafeTensors::deserialize(&data)?;
        let integers = |name: &str| -> Result<Vec<i64>> {
            let t = tensors.tensor(name)?;
            ensure!(
                t.dtype() == Dtype::I64,
                "image fixture integer dtype mismatch"
            );
            Ok(t.data()
                .as_chunks::<8>()
                .0
                .iter()
                .map(|v| i64::from_le_bytes(*v))
                .collect())
        };
        let ids = integers("input_ids")?
            .into_iter()
            .map(u32::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let modalities = integers("mm_token_type_ids")?
            .into_iter()
            .map(u8::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let grid = integers("image_grid_thw")?;
        ensure!(grid.len() == 3, "capture fixture must contain one image");
        let grids = [crate::vision_input::ImageGrid {
            t: grid[0].try_into()?,
            h: grid[1].try_into()?,
            w: grid[2].try_into()?,
        }];
        let pixels = tensors.tensor("pixel_values_fp32")?;
        ensure!(pixels.dtype() == Dtype::F32, "capture pixels must be FP32");
        let pixels: Vec<_> = pixels
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect();
        let input = crate::vision_input::MultimodalInput {
            audio: &[],
            input_ids: &ids,
            modality_ids: &modalities,
            grids: &grids,
            pixel_values: &pixels,
        };
        engine.prepare_multimodal(&input, None)?;
        ensure!(
            ids.len() % chunk == 1 && ids.len() + 3 <= capacity,
            "use the tiny/marker fixture for M1 tail and replay room"
        );
        ids
    } else {
        (0..257).map(|i| 1 + i % 31).collect()
    };
    for part in ids.chunks(chunk) {
        engine.prepare(part.len())?;
        engine
            .state
            .set_sequence(&s, engine.position as u32, part.len() as u32, chunk as u32)?;
        s.memcpy_htod(part, &mut engine.work.ids.slice_mut(..part.len()))?;
        engine.run_step(
            Step {
                rows: part.len(),
                input: Input::Ids,
                head: Head::Last,
                mask: Mask::Causal,
            },
            None,
        )?;
        engine.position += part.len();
    }
    let prefix = ids.len();
    s.memcpy_htod(&[prefix as i32], &mut engine.work.position)?;
    s.memcpy_htod(&[prefix as i32 + 1], &mut engine.work.length)?;
    engine
        .state
        .set_sequence(&s, prefix as u32, 1, chunk as u32)?;
    s.synchronize()?;

    fn state_bits(engine: &Engine) -> Result<Vec<u8>> {
        let s = &engine.device.stream;
        let mut bits = Vec::with_capacity(engine.state.bytes() + 32);
        for state in &engine.state.gdn {
            for buffer in [&state.s, &state.history] {
                for value in s.clone_dtoh(buffer)? {
                    bits.extend_from_slice(&value.to_bits().to_le_bytes());
                }
            }
        }
        for kv in &engine.state.kv {
            for buffer in [&kv.k, &kv.v] {
                for value in s.clone_dtoh(buffer)? {
                    bits.extend_from_slice(&value.to_bits().to_le_bytes());
                }
            }
        }
        for value in s.clone_dtoh(engine.state.sequence.as_ref().context("metadata missing")?)? {
            bits.extend_from_slice(&value.to_le_bytes());
        }
        for value in engine
            .qwen
            .as_ref()
            .context("Q38 runtime missing")?
            .position_values(s)?
        {
            bits.extend_from_slice(&value.to_le_bytes());
        }
        for value in s.clone_dtoh(&engine.work.token)? {
            bits.extend_from_slice(&value.to_le_bytes());
        }
        for buffer in [&engine.work.position, &engine.work.length] {
            for value in s.clone_dtoh(buffer)? {
                bits.extend_from_slice(&value.to_le_bytes());
            }
        }
        bits.extend_from_slice(&engine.position.to_le_bytes());
        Ok(bits)
    }
    let committed = state_bits(&engine)?;
    for occurrence in [1, 2] {
        engine.capture_fail_after_layer = Some((0, occurrence));
        ensure!(
            engine.capture().is_err(),
            "injected warmup failure was ignored"
        );
        ensure!(
            engine.poisoned && engine.graph.is_none(),
            "failed capture published a graph or remained healthy"
        );
        ensure!(
            state_bits(&engine)? == committed,
            "failed warmup did not restore committed state"
        );
        engine.capture_fail_after_layer = None;
        // The fixture reuses the restored state; ordinary load returns its capture error.
        engine.poisoned = false;
    }
    engine.capture()?;
    ensure!(
        state_bits(&engine)? == committed,
        "nonzero-prefix capture changed committed state"
    );
    // Capture's write window is one row. The replay comparison needs three rows.
    let mut seed = crate::backend::cuda::state::StateCheckpoint::new(
        &engine.state,
        &engine.model_spec,
        3,
        &s,
    )?;
    seed.save(&engine.state, &engine.work.token, prefix, &s, None)?;
    let mut replay_tokens = Vec::new();
    for _ in 0..3 {
        engine
            .graph
            .as_ref()
            .context("decode graph missing")?
            .launch()?;
        engine.position += 1;
        replay_tokens.push(engine.token()?);
    }
    engine.check_logits()?;
    let replay_state = state_bits(&engine)?;
    let replay_logits = s.clone_dtoh(&engine.work.logits)?;
    seed.restore(&mut engine.state, &mut engine.work.token, &s)?;
    s.memcpy_htod(&[prefix as i32], &mut engine.work.position)?;
    s.memcpy_htod(&[prefix as i32 + 1], &mut engine.work.length)?;
    engine.position = prefix;
    ensure!(
        state_bits(&engine)? == committed,
        "replay seed restore changed committed state"
    );
    let mut eager_tokens = Vec::new();
    for _ in 0..3 {
        engine.run_decode_step(None)?;
        engine.position += 1;
        eager_tokens.push(engine.token()?);
    }
    ensure!(eager_tokens == replay_tokens, "eager/graph tokens differ");
    ensure!(
        state_bits(&engine)? == replay_state,
        "eager/graph S/history/KV/meta/token differ"
    );
    ensure!(
        s.clone_dtoh(&engine.work.logits)? == replay_logits,
        "eager/graph logits differ"
    );
    engine.closure.expect_captures(3)?;
    engine.check_graphs()?;
    engine.reset()?;
    ensure!(engine.images.is_none(), "reset retained image features");
    ensure!(
        engine
            .qwen
            .as_ref()
            .context("Q38 runtime missing")?
            .position_values(&s)?
            == crate::vision_input::PositionPlan::text(1, capacity)?.packed_axes()?,
        "reset retained image coordinates"
    );
    for state in &engine.state.gdn {
        for buffer in [&state.s, &state.history] {
            ensure!(
                s.clone_dtoh(buffer)?.iter().all(|v| v.to_bits() == 0),
                "reset retained recurrent state"
            );
        }
    }
    engine.closure.ready(Instant::now())?;
    engine.check_ready()?;
    engine.poisoned = true;
    ensure!(
        engine.check_ready().is_err(),
        "poisoned engine reported Ready"
    );
    engine.reset()?;
    engine.check_ready()?;
    eprintln!(
        "Q38_ENGINE_G7 nonzero_capture_restore/warmup_and_capture_failure_restore/repeated_graph_eager/state_bits/logits/reset/ready_poison PASS"
    );
    Ok(())
}
