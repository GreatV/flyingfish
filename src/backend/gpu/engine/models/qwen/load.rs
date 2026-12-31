use super::runtime::attention_kv_stage_elements;
use super::{CHUNK_ALIGNMENT, default_chunk};
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::contracts::view;
use crate::backend::gpu::ops::attention::d256::AttentionBindings;
use crate::backend::gpu::ops::attention::d256::FullAttentionOps;
use crate::backend::gpu::ops::attention::d256::FullAttentionPlan;
use crate::backend::gpu::ops::attention::d256::PositionBindings;
use crate::backend::gpu::ops::attention::decode::CausalDecodeD512;
use crate::backend::gpu::ops::attention::decode::RingDecode;
use crate::backend::gpu::ops::attention::dsa::DsaPlan;
use crate::backend::gpu::ops::attention::flash::Flash;
use crate::backend::gpu::ops::attention::flash::Score;
use crate::backend::gpu::ops::common::CommonOpsRef;
use crate::backend::gpu::ops::gdn::GdnGateInput;
use crate::backend::gpu::ops::gdn::GdnOps;
use crate::backend::gpu::weights::StoredTensor;
use crate::backend::gpu::weights::WeightCatalog;
use crate::backend::{HcLayerWeights, HcRuntime, HcSublayerWeights};
use crate::format::checkpoint::manifest::glm5_next;
use crate::plan::gdn::GdnPolicy;
#[cfg(feature = "cuda")]
use crate::plan::linear::LayerDequantPlan;
use crate::plan::op_contract::AttentionLimits;
use crate::plan::op_contract::FullAttentionSpec;
use crate::plan::op_contract::GdnSpec;

#[cfg(feature = "rocm")]
use super::runtime::Layer;
use super::*;

type AttentionMixerSetup<'a> = (
    Option<&'a crate::backend::gpu::engine::state::MixerWork>,
    &'a CudaSlice<u64>,
    &'a CommonOpsRef,
    Option<AttentionLimits>,
    &'a CudaSlice<i32>,
    (usize, bool),
);

fn take_glm_hc_weights(
    catalog: &mut WeightCatalog,
    spec: &crate::model_spec::ModelSpec,
) -> Result<Vec<HcLayerWeights>> {
    let mut weights = Vec::with_capacity(spec.layers.len());
    let hidden = spec.hidden as usize;
    for layer in 0..spec.layers.len() {
        let prefix = format!("model.language_model.layers.{layer}");
        let mut take = |suffix: &str, dtype: safetensors::Dtype, shape: &[usize]| {
            let name = format!("{prefix}.{suffix}");
            let entry = catalog
                .manifest
                .entries
                .get(&name)
                .with_context(|| format!("missing GLM mHC tensor {name}"))?;
            ensure!(
                entry.dtype == dtype && entry.shape == shape,
                "GLM mHC tensor mismatch {name}: dtype={:?} shape={:?}",
                entry.dtype,
                entry.shape
            );
            match catalog.tensors.remove(&name) {
                Some(StoredTensor::Bytes(value)) => Ok(value),
                _ => anyhow::bail!("GLM mHC tensor is not uploaded native bytes: {name}"),
            }
        };
        let mut sublayer = |base: &str| -> Result<HcSublayerWeights> {
            Ok(HcSublayerWeights {
                fn_w: take(
                    &format!("{base}{}", glm5_next::GLM_HC_FN_SUFFIX),
                    safetensors::Dtype::BF16,
                    &[24, 4 * hidden],
                )?,
                base: take(
                    &format!("{base}{}", glm5_next::GLM_HC_BASE_SUFFIX),
                    safetensors::Dtype::F32,
                    &[24],
                )?,
                scale: take(
                    &format!("{base}{}", glm5_next::GLM_HC_SCALE_SUFFIX),
                    safetensors::Dtype::F32,
                    &[3],
                )?,
            })
        };
        weights.push(HcLayerWeights {
            attn: sublayer(glm5_next::GLM_HC_ATTN)?,
            ffn: sublayer(glm5_next::GLM_HC_FFN)?,
        });
    }
    Ok(weights)
}
pub(in crate::backend::gpu::engine) struct GlmDsaOutputs {
    pub(in crate::backend::gpu::engine) packed: CudaSlice<bf16>,
    pub(in crate::backend::gpu::engine) selected: CudaSlice<i32>,
    pub(in crate::backend::gpu::engine) scores: CudaSlice<f32>,
    pub(in crate::backend::gpu::engine) margins: CudaSlice<f32>,
    pub(in crate::backend::gpu::engine) indices: CudaSlice<i32>,
}
impl GlmDsaOutputs {
    pub(in crate::backend::gpu::engine) fn new(rows: usize, s: &Arc<CudaStream>) -> Result<Self> {
        Ok(Self {
            packed: s.alloc_zeros(rows * 257)?,
            selected: s.alloc_zeros(rows * 512)?,
            scores: s.alloc_zeros(rows * 512)?,
            margins: s.alloc_zeros(rows)?,
            indices: s.alloc_zeros(rows * 2051)?,
        })
    }

    pub(super) fn pack_index(
        &mut self,
        stream: &Arc<CudaStream>,
        input: &CudaSlice<bf16>,
        starts: [usize; 2],
        rows: usize,
    ) -> Result<()> {
        for (column, start) in starts.into_iter().enumerate() {
            crate::backend::gpu::copy::columns(
                stream,
                &input.slice(start..start + rows * 128),
                &mut self.packed,
                crate::backend::gpu::copy::Rect {
                    rows,
                    width: 128,
                    src_pitch: 128,
                    src_col: 0,
                    dst_pitch: 257,
                    dst_col: column * 128,
                },
            )?;
        }
        Ok(())
    }
}

pub(super) fn check_qwen_path_arch(
    arch: &crate::backend::setup::DeviceArchitecture,
    model: crate::model_spec::Architecture,
) -> Result<()> {
    ensure!(
        !arch.fp16_stored_half()
            || !matches!(
                model,
                crate::model_spec::Architecture::Gemma4
                    | crate::model_spec::Architecture::EmbeddingGemma2
                    | crate::model_spec::Architecture::Glm5Next
            ),
        "{model:?} requires native BF16 (sm80+); {arch} uses FP16 half storage"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
pub(super) fn qualify_head(
    arch: &crate::backend::setup::DeviceArchitecture,
    model: crate::model_spec::Architecture,
    mode: crate::backend::gpu::engine::SetupMode,
    draft: bool,
    resident_bf16: bool,
) -> bool {
    use crate::backend::gpu::engine::SetupMode;
    matches!(arch, crate::backend::setup::DeviceArchitecture::Cuda(121))
        && model == crate::model_spec::Architecture::Qwen35Text
        && matches!(mode, SetupMode::Prepare | SetupMode::Ready)
        && !draft
        && resident_bf16
}

impl Engine {
    pub(in crate::backend::gpu::engine) fn load_qwen(
        dir: &Path,
        ordinal: usize,
        capacity: usize,
        requested_chunk: Option<usize>,
        settings: Settings,
        mode: crate::backend::gpu::engine::SetupMode,
        model_spec: crate::model_spec::ModelSpec,
    ) -> Result<Self> {
        match model_spec.architecture {
            crate::model_spec::Architecture::Flint => require_flint_geometry(&model_spec)?,
            crate::model_spec::Architecture::Glm5Next => require_glm_geometry(&model_spec)?,
            crate::model_spec::Architecture::Gemma4
            | crate::model_spec::Architecture::EmbeddingGemma2 => {
                require_gemma_geometry(&model_spec)?
            }
            _ => require_qwen35_geometry(&model_spec)?,
        }
        let write = mode.writes();
        #[cfg(feature = "cuda")]
        let reserve_mtp = matches!(mode, crate::backend::gpu::engine::SetupMode::Mtp { .. });
        #[cfg(feature = "rocm")]
        let reserve_mtp = false;
        #[cfg(feature = "rocm")]
        ensure!(
            matches!(
                model_spec.architecture,
                crate::model_spec::Architecture::MiniCpmV47
                    | crate::model_spec::Architecture::Qwen35Text
                    | crate::model_spec::Architecture::Flint
                    | crate::model_spec::Architecture::Gemma4
                    | crate::model_spec::Architecture::Glm5Next
            ) && settings.kv_format == crate::generate::kv::KvFormat::Bf16,
            "HIP hybrid setup requires MiniCPM-V-4.7, Qwen3.8, Flint, Gemma 4 or GLM-5.3 with BF16 KV"
        );
        let glm = model_spec.architecture == crate::model_spec::Architecture::Glm5Next;
        ensure!(
            model_spec.moe.is_none() || !reserve_mtp || glm,
            "MoE MTP attachment is not bound: architecture={:?}",
            model_spec.architecture
        );
        ensure!(
            model_spec.moe.is_none() || !settings.prefix_cache,
            "MoE prefix_cache=true has no delegated-expert content identity"
        );
        let started = Instant::now();
        let flint = model_spec.architecture == crate::model_spec::Architecture::Flint;
        let gemma = matches!(
            model_spec.architecture,
            crate::model_spec::Architecture::Gemma4
                | crate::model_spec::Architecture::EmbeddingGemma2
        );
        if model_spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
            ensure!(
                !settings.prefix_cache
                    && settings.draft_model.is_none()
                    && !reserve_mtp
                    && settings.kv_format == crate::generate::kv::KvFormat::Bf16,
                "EmbeddingGemma-2 supports only resident BF16 whole-input embedding"
            );
        }
        let attention = if flint || glm || gemma {
            None
        } else {
            Some(FullAttentionSpec::from_model(&model_spec)?)
        };
        let gdn = if flint || gemma {
            None
        } else {
            Some(GdnSpec::from_model(&model_spec)?)
        };
        let kv_width = model_spec.kv_heads * model_spec.head_dim;
        ensure!(
            !flint || settings.kv_format == crate::generate::kv::KvFormat::Bf16,
            "Flint requires BF16 KV, received {:?}",
            settings.kv_format
        );
        let config = model_spec.config();
        let draft_config = settings
            .draft_model
            .as_deref()
            .filter(|_| model_spec.moe.is_some())
            .map(|path| crate::models::dspark::DraftConfig::read(path, &config))
            .transpose()?;
        ensure!(
            draft_config.is_none() || settings.kv_format == crate::generate::kv::KvFormat::Bf16,
            "MoE DSpark requires BF16 target KV, received {:?}",
            settings.kv_format
        );
        let verify_rows = match mode {
            #[cfg(feature = "cuda")]
            crate::backend::gpu::engine::SetupMode::Mtp { verify_rows } => verify_rows,
            _ => draft_config
                .as_ref()
                .map(|draft| draft.target_rows(&model_spec))
                .transpose()?
                .unwrap_or(if glm {
                    1
                } else {
                    crate::generate::mtp::MAX_VERIFY_ROWS
                }),
        };
        let verification = (verify_rows, draft_config.is_some());
        let capture_layers = if let Some(draft) = &draft_config {
            Some(draft.target_layer_ids.clone())
        } else {
            settings
                .draft_model
                .as_deref()
                .map(|path| crate::models::dspark::read_capture_layers(path, &config))
                .transpose()?
        };
        let target_transaction_bytes = draft_config
            .as_ref()
            .map(|draft| draft.target_state_bytes(&model_spec))
            .transpose()?
            .unwrap_or(0);
        let draft_row_bytes = draft_config
            .as_ref()
            .map(|draft| draft.workspace_row_bytes())
            .transpose()?
            .unwrap_or(0);
        let target_head_bytes = if draft_config.is_some() {
            (model_spec.vocab as usize)
                .checked_mul(size_of::<bf16>())
                .and_then(|n| n.checked_add(size_of::<i32>() + size_of::<u32>()))
                .and_then(|n| n.checked_mul(verify_rows))
                .context("DSpark all-row head byte count overflow")?
        } else {
            0
        };
        ensure!(
            !settings.spec_budget.is_tree(),
            "Qwen DSpark proposal/tree execution is not bound"
        );
        let capture_row_bytes = capture_layers
            .as_ref()
            .map(|ids| {
                ids.len()
                    .checked_mul(config.hidden_size)
                    .and_then(|n| n.checked_mul(size_of::<bf16>()))
                    .context("capture row byte count overflow")
            })
            .transpose()?
            .unwrap_or(0);
        ensure!(
            capacity >= MIN_CAPACITY && capacity <= model_spec.max_position as usize,
            "invalid Q38 capacity"
        );
        // Reject an incomplete operator plan before allocating model weights.
        let runtime = settings
            .runtime_dir
            .as_deref()
            .context("Q38 setup requires runtime directory")?
            .to_owned();
        std::fs::create_dir_all(&runtime)?;
        let device = Device::new(ordinal)?;
        check_qwen_path_arch(&device.info.arch, model_spec.architecture)?;
        let (layer_exit, media_bytes): (Option<(usize, usize)>, usize) = match mode {
            crate::backend::gpu::engine::SetupMode::Media { reserved_bytes } => (
                None,
                reserved_bytes[usize::from(device.info.arch.fp16_stored_half())],
            ),
            #[cfg(feature = "cuda")]
            crate::backend::gpu::engine::SetupMode::LayerExit {
                last,
                visits,
                media_reserved,
            } => (
                Some((last, visits)),
                media_reserved.map_or(0, |r| r[usize::from(device.info.arch.fp16_stored_half())]),
            ),
            _ => (None, 0),
        };
        #[cfg(feature = "cuda")]
        ensure!(
            model_spec.linear_format != crate::model_spec::LinearFormat::NvFp4
                || !device.info.arch.fp16_stored_half(),
            "whole-model NVFP4 Qwen execution requires FP16 recurrent activations and weight placement on {}",
            device.info.arch
        );
        #[cfg(feature = "cuda")]
        ensure!(
            !matches!(
                model_spec.linear_format,
                crate::model_spec::LinearFormat::Fp8E4m3Block { .. }
            ) || !device.info.arch.fp16_stored_half(),
            "whole-model block-FP8 Qwen backbone execution is not yet supported on {}",
            device.info.arch
        );
        #[cfg(feature = "cuda")]
        Runtime::workspace(
            &model_spec,
            1,
            capacity,
            GdnPolicy::P2,
            verification,
            Some(&device.stream),
        )?;
        let closure = Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
            write,
            format!(
                "run calibrate with model={dir:?} draft={:?} capacity={capacity} runtime={runtime:?}",
                settings.draft_model
            ),
        ));
        let gdn_policy = GdnPolicy::for_model(&device.info, model_spec.architecture);
        #[cfg(feature = "rocm")]
        Runtime::workspace(
            &model_spec,
            1,
            capacity,
            gdn_policy,
            verification,
            Some(&device.stream),
        )?;
        let s = &device.stream;
        let state = crate::backend::gpu::engine::mixer_state::StateStore::new_with_format(
            &model_spec,
            capacity,
            settings.kv_format,
            s,
        )?;
        let setup_kv = || -> Result<_> {
            let kv_scratch = if settings.kv_format == crate::generate::kv::KvFormat::Bf16 {
                None
            } else {
                Some((
                    s.alloc_zeros::<bf16>(capacity * kv_width as usize)?,
                    s.alloc_zeros::<bf16>(capacity * kv_width as usize)?,
                ))
            };
            let capture_checkpoint = if glm
                || model_spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2
            {
                None
            } else {
                Some(
                    crate::backend::gpu::engine::mixer_state::StateCheckpoint::new(
                        &state,
                        &model_spec,
                        1,
                        s,
                    )?,
                )
            };
            Ok((kv_scratch, capture_checkpoint))
        };
        let early_kv = gemma.then(setup_kv).transpose()?;
        let setup_blas = || -> Result<_> {
            let ops = Ops::new(&device.ctx)?;
            #[cfg(feature = "cuda")]
            let mut blas = Blas::new(&device, &ops, &runtime, closure.clone())?;
            #[cfg(feature = "rocm")]
            let mut blas = Blas::new(device.stream.clone())?;
            if model_spec.linear_format.fp8_layout().is_some() {
                blas.enable_fp8(&device.ctx)?;
            }
            #[cfg(feature = "cuda")]
            if model_spec.linear_format == crate::model_spec::LinearFormat::NvFp4 {
                blas.enable_nvfp4(&device)?;
            }
            Ok((ops, blas))
        };
        let early_blas = gemma.then(setup_blas).transpose()?;
        let prefix_cache = settings.prefix_cache;
        let block_fp8 = matches!(
            model_spec.linear_format,
            crate::model_spec::LinearFormat::Fp8E4m3Block { .. }
        );
        // Block-FP8 below sm80 keeps the resident catalog: dense streaming stores BF16 entries as FP16 there.
        let mut catalog = if model_spec.moe.is_none()
            && (model_spec.linear_format == crate::model_spec::LinearFormat::Bf16
                || (block_fp8 && !device.info.arch.fp16_stored_half()))
        {
            let rows = requested_chunk.unwrap_or(capacity.min(1024));
            let fixed = Runtime::fixed_bytes(&model_spec, capacity)?;
            let transient = Runtime::workspace(
                &model_spec,
                rows,
                capacity,
                gdn_policy,
                verification,
                Some(s),
            )?
            .checked_add(
                Runtime::row_bytes(&model_spec)?
                    .checked_mul(rows)
                    .context("dense row reservation overflow")?,
            )
            .and_then(|n| n.checked_add(fixed))
            .context("dense workspace reservation overflow")?;
            if let Some(exit) = layer_exit {
                WeightCatalog::load_dense_layer_exit(
                    (dir, &runtime),
                    &model_spec,
                    &device,
                    (transient, media_bytes, 0),
                    exit,
                )?
            } else {
                WeightCatalog::load_dense(
                    (dir, &runtime),
                    &model_spec,
                    &device,
                    transient,
                    media_bytes,
                    prefix_cache,
                    0,
                )?
            }
        } else if prefix_cache {
            WeightCatalog::load_for_prefix_cache(dir, &model_spec, &device)?
        } else {
            WeightCatalog::load(dir, &model_spec, &device)?
        };
        let glm_hc_weights = if glm {
            take_glm_hc_weights(&mut catalog, &model_spec)?
        } else {
            Vec::new()
        };
        let prefix_identity_load_ms = catalog.load_wall_ms;
        let mut prefix_identity = if prefix_cache {
            let upload_sha = catalog
                .upload_content_sha256
                .clone()
                .context("prefix-cache upload hash missing")?;
            let upload_bytes = catalog
                .upload_hashed_bytes
                .context("prefix-cache upload byte count missing")?;
            ensure!(
                upload_bytes == catalog.bytes,
                "prefix-cache upload hash byte count differs from uploaded weights"
            );
            Some(PrefixIdentity::from_prefix_cache(
                dir,
                &text_rope_context_sha256(capacity)?,
                &model_spec,
                &upload_sha,
                upload_bytes,
            )?)
        } else {
            None
        };
        if let Some(identity) = prefix_identity.as_mut() {
            identity.attention_kv_dtype = settings.kv_format.tag().into();
        }
        #[cfg(all(test, feature = "cuda"))]
        crate::backend::gpu::engine::models::clef_flash::gate_suite::apply_test_plants(
            &mut catalog,
            &device,
        )?;
        #[cfg(feature = "cuda")]
        let embed_source = layer_exit
            .map(|_| catalog.layer_exit_embed(dir))
            .transpose()?;
        let weights = if layer_exit.is_some() {
            catalog.take_layer_exit_globals(&device)?
        } else {
            catalog.take_globals()?
        };
        let (mut kv_scratch, capture_checkpoint) = match early_kv {
            Some(fixed) => fixed,
            None => setup_kv()?,
        };
        let (ops, mut blas) = match early_blas {
            Some(fixed) => fixed,
            None => setup_blas()?,
        };
        #[cfg(feature = "cuda")]
        let active_layers = layer_exit.map_or(model_spec.layers.len(), |(last, _)| last + 1);
        #[cfg(feature = "cuda")]
        let max_dequant_bytes = (0..active_layers)
            .map(|i| {
                LayerDequantPlan::from_model(&catalog.manifest, i as u32, &model_spec)
                    .map(|p| p.bytes)
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .max()
            .context("missing Q38 layers")?;
        #[cfg(feature = "rocm")]
        let max_dequant_bytes = 0u64;
        #[cfg(feature = "cuda")]
        let mut arena_bytes = if model_spec.linear_format == crate::model_spec::LinearFormat::NvFp4
            || (model_spec.linear_format == crate::model_spec::LinearFormat::Fp8E4m3Channel
                && model_spec.moe.is_none())
        {
            0u64
        } else {
            max_dequant_bytes
        };
        #[cfg(feature = "rocm")]
        let arena_bytes = max_dequant_bytes;
        #[cfg(feature = "cuda")]
        let mut arena = if arena_bytes == 0 {
            None
        } else {
            Some(s.alloc_zeros::<u8>(usize::try_from(arena_bytes)?)?)
        };
        #[cfg(feature = "rocm")]
        let arena = if arena_bytes == 0 {
            None
        } else {
            Some(s.alloc_zeros::<u8>(usize::try_from(arena_bytes)?)?)
        };
        let mut draft = if let Some(draft_config) = &draft_config {
            let path = settings
                .draft_model
                .as_deref()
                .context("draft config has no checkpoint path")?;
            let mut draft = crate::backend::gpu::engine::models::mtp::draft::Draft::new(
                path,
                &device,
                &config,
                capacity,
                draft_config.verify_rows()?,
                &mut blas,
                crate::backend::gpu::ops::markov::ScoreRounding::F32,
            )?;
            draft.setup_attention(&device, &ops, &config, &runtime, &closure)?;
            Some(draft)
        } else {
            None
        };
        device.finish_upload()?;
        // One pair of route handles for the native MoE plans, made before the reading the plan is priced
        // against.
        #[cfg(feature = "cuda")]
        let route = glm
            .then(|| {
                let experts = model_spec.moe.as_ref().map_or(0, |moe| moe.experts);
                crate::backend::gpu::ops::moe::route::RouteHandles::with_logits(
                    s,
                    1,
                    experts as usize,
                    model_spec.hidden as usize,
                )
            })
            .transpose()?;
        #[cfg(feature = "rocm")]
        let route = glm
            .then(|| crate::backend::gpu::ops::moe::route::RouteHandles::new(s))
            .transpose()?;
        #[cfg(not(any(feature = "cuda", feature = "rocm")))]
        let route: Option<crate::backend::gpu::ops::moe::route::RouteHandles> = None;
        let (free, total, _) = device.pool_memory()?;
        let unified = device.unified_pool()?;
        // The device reading of the same moment, on one pool of host and device, for the record.
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        let pool_device_reading = if unified {
            Some(device.ctx.mem_get_info()?.0)
        } else {
            None
        };
        #[cfg(not(any(feature = "cuda", feature = "rocm")))]
        let pool_device_reading: Option<usize> = None;
        #[cfg(feature = "cuda")]
        let glm_mtp_bytes = if reserve_mtp && glm {
            crate::backend::gpu::engine::models::mtp::GlmMtpRuntime::attachment_bytes(
                &device,
                &model_spec,
                capacity,
                verify_rows,
            )?
            .checked_add(crate::generate::mtp::GLM_PREFILL_ROW_BYTES)
            .context("GLM MTP attachment reservation overflow")?
        } else {
            0
        };
        #[cfg(feature = "rocm")]
        let glm_mtp_bytes = 0usize;
        let mtp_budget = (reserve_mtp && !glm)
            .then(|| crate::generate::mtp::AttachmentBudget::new(&model_spec, capacity))
            .transpose()?;
        let request = crate::generate::prefill::WorkspaceRequest {
            capacity,
            requested: requested_chunk,
            free_after_resident: free,
            total,
            alignment: CHUNK_ALIGNMENT,
            row_bytes: Runtime::row_bytes(&model_spec)?
                .checked_add(mtp_budget.as_ref().map_or(0, |b| b.row_bytes))
                .and_then(|bytes| bytes.checked_add(capture_row_bytes))
                .and_then(|bytes| bytes.checked_add(draft_row_bytes))
                .context("combined row bytes overflow")?,
            fixed_transient_bytes: Runtime::fixed_bytes(&model_spec, capacity)?
                .checked_add(mtp_budget.as_ref().map_or(0, |b| b.fixed_bytes))
                .and_then(|bytes| bytes.checked_add(glm_mtp_bytes))
                .and_then(|bytes| bytes.checked_add(target_transaction_bytes))
                .and_then(|bytes| bytes.checked_add(target_head_bytes))
                .and_then(|bytes| bytes.checked_add(media_bytes))
                .context("combined fixed bytes overflow")?,
        };
        let expert_setup = if model_spec.moe.is_some() && !glm {
            Some(crate::backend::gpu::engine::moe::Setup::new(
                &device,
                &model_spec,
                &catalog.manifest,
                dir,
                &runtime,
                write,
                (
                    request,
                    if draft.is_some() { verify_rows } else { 1 },
                    verify_rows,
                    capture_row_bytes
                        .checked_add(draft_row_bytes)
                        .context("draft context row bytes overflow")?,
                    draft.as_ref().map(|d| &d.config),
                ),
            )?)
        } else {
            None
        };
        let (native_budget, native_floor_bytes) = if glm {
            let layers = crate::experts::catalogue::ExpertGeometry::from_model(&model_spec)?.layers;
            let native_request = crate::generate::prefill::WorkspaceRequest {
                capacity: capacity.min(crate::plan::linear::MAX_SKINNY_ROWS),
                alignment: 1,
                ..request
            };
            // The floor of the native expert staging is priced with every row count: its device
            // bytes, and on one pool its host bytes too.
            let floor = |rows: usize| {
                let (floor_device, floor_host) =
                    crate::backend::gpu::engine::moe::Slots::staging_floor(
                        &device,
                        &model_spec,
                        dir,
                        rows as u32,
                    )?;
                usize::try_from(
                    floor_device
                        .checked_add(if unified { floor_host } else { 0 })
                        .context("native GLM expert floor overflow")?,
                )
                .context("native GLM expert floor exceeds the address space")
            };
            let workspace = |rows: usize, waves: u32| {
                Runtime::workspace(
                    &model_spec,
                    rows,
                    capacity,
                    gdn_policy,
                    verification,
                    Some(s),
                )?
                .checked_add(Runtime::native_workspace(
                    &model_spec,
                    &catalog.manifest,
                    rows,
                    waves,
                )?)
                .context("native GLM workspace overflow")?
                .checked_add(floor(rows)?)
                .context("native GLM workspace with the expert floor overflow")
            };
            let select = |rows: usize| Ok(1usize << (usize::BITS - 1 - rows.leading_zeros()));
            let all_layers_workspace = workspace(1, layers)?;
            let one_row_all_layers = native_request
                .row_bytes
                .checked_add(native_request.fixed_transient_bytes)
                .and_then(|bytes| bytes.checked_add(all_layers_workspace))
                .context("native GLM all-layer byte count overflow")?;
            let available = request
                .free_after_resident
                .checked_sub(request.total / 16)
                .context("native GLM reserve exceeds free memory")?;
            let waves = if one_row_all_layers <= available {
                layers
            } else {
                1
            };
            let budget = crate::generate::prefill::WorkspaceBudget::new(
                native_request,
                |rows| workspace(rows, waves),
                select,
            )?;
            let floor_bytes = floor(budget.plan.chunk)?;
            let slots_bytes =
                Runtime::native_workspace_slots(&model_spec, budget.plan.chunk, waves)?;
            let staging_reserved = floor_bytes
                .checked_add(slots_bytes)
                .context("native GLM staging reservation overflow")?;
            (Some(budget), staging_reserved)
        } else {
            (None, 0)
        };
        let mtp_split = Runtime::mtp_decode_split(&model_spec);
        let compact_workspace =
            if glm || flint || settings.kv_format == crate::generate::kv::KvFormat::Bf16 {
                0
            } else {
                Runtime::verify_workspace(
                    attention
                        .as_ref()
                        .context("Q38 attention specification missing")?,
                    verify_rows,
                    capacity,
                    mtp_split,
                )?
                .bytes as usize
            };
        let dense_budget;
        let mut dense_prompt_bytes = 0;
        let budget = if let Some(native) = &native_budget {
            native
        } else if let Some(setup) = &expert_setup {
            &setup.workspace.mixer
        } else {
            let workspace = |rows| {
                let target = Runtime::workspace(
                    &model_spec,
                    rows,
                    capacity,
                    gdn_policy,
                    verification,
                    Some(s),
                )?
                .max(compact_workspace);
                target
                    .checked_add(
                        mtp_budget
                            .as_ref()
                            .map(|b| b.workspace(rows))
                            .transpose()?
                            .unwrap_or(0),
                    )
                    .context("Q38 combined workspace overflow")
            };
            let prompt_direct_max_rows = crate::generate::prefill::prompt_direct_max_rows(
                &model_spec.linear_format,
                #[cfg(feature = "cuda")]
                blas.direct_fp8_rows(),
                #[cfg(feature = "cuda")]
                || Ok(blas.fp8_ops()?.channel_direct_rows()),
                #[cfg(feature = "cuda")]
                || Ok(blas.nvfp4_ops()?.direct_max_rows()),
            )?;
            let solve_dense = |req: crate::generate::prefill::WorkspaceRequest| {
                crate::generate::prefill::dense_workspace_budget(
                    req,
                    prompt_direct_max_rows,
                    workspace,
                    |admitted| Ok(default_chunk(admitted)),
                    |chunk| {
                        crate::generate::prefill::dense_prompt_bytes(
                            &model_spec,
                            capacity,
                            chunk,
                            settings.kv_format,
                            prompt_direct_max_rows,
                        )
                    },
                )
            };
            #[cfg(feature = "cuda")]
            if matches!(
                model_spec.linear_format,
                crate::model_spec::LinearFormat::NvFp4
                    | crate::model_spec::LinearFormat::Fp8E4m3Channel
            ) {
                let dequant_bytes = usize::try_from(max_dequant_bytes)?;
                let req_with_arena = crate::generate::prefill::WorkspaceRequest {
                    fixed_transient_bytes: request
                        .fixed_transient_bytes
                        .checked_add(dequant_bytes)
                        .context("materialization arena reservation overflow")?,
                    ..request
                };
                if capacity <= prompt_direct_max_rows
                    || requested_chunk.is_some_and(|c| c <= prompt_direct_max_rows)
                {
                    (dense_budget, dense_prompt_bytes) = solve_dense(request)?;
                } else if requested_chunk.is_some() {
                    (dense_budget, dense_prompt_bytes) = solve_dense(req_with_arena)?;
                    arena_bytes = max_dequant_bytes;
                    arena = Some(s.alloc_zeros::<u8>(dequant_bytes)?);
                } else if let Ok((b, p_bytes)) = solve_dense(req_with_arena)
                    && b.plan.chunk > prompt_direct_max_rows
                {
                    dense_budget = b;
                    dense_prompt_bytes = p_bytes;
                    arena_bytes = max_dequant_bytes;
                    arena = Some(s.alloc_zeros::<u8>(dequant_bytes)?);
                } else {
                    dense_budget = crate::generate::prefill::WorkspaceBudget::new(
                        crate::generate::prefill::WorkspaceRequest {
                            capacity: request.capacity.min(prompt_direct_max_rows),
                            ..request
                        },
                        workspace,
                        |admitted| Ok(default_chunk(admitted)),
                    )?;
                    dense_prompt_bytes = 0;
                }
            } else {
                (dense_budget, dense_prompt_bytes) = solve_dense(request)?;
            }
            #[cfg(not(feature = "cuda"))]
            {
                (dense_budget, dense_prompt_bytes) = solve_dense(request)?;
            }
            &dense_budget
        };
        // Pool budget after the workspace alone (excluding the staging floor and wave slots
        // already priced inside `planned_transient_bytes`).
        let pool_budget = if unified {
            Some(crate::experts::plan::one_pool_staging_budget(
                free,
                request.total,
                budget.planned_transient_bytes,
                native_floor_bytes,
            )?)
        } else {
            None
        };
        let chunk = budget.plan.chunk;
        let rows = expert_setup
            .as_ref()
            .map_or(chunk, |setup| setup.workspace.workspace_rows);
        let context_rows = if draft.is_some() {
            expert_setup
                .as_ref()
                .context("draft context requires expert span setup")?
                .workspace
                .candidate
                .span_rows as usize
        } else {
            rows
        };
        ensure!(
            !(reserve_mtp || draft.is_some()) || rows >= verify_rows,
            "speculative chunk {rows} cannot fit {verify_rows} verification rows"
        );
        if let Some(draft) = &mut draft {
            draft.grow(context_rows)?;
        }
        let target_workspace = if gemma {
            RingDecode::workspace(
                model_spec.q_heads as usize,
                model_spec
                    .layers
                    .iter()
                    .filter_map(|l| l.sliding_window)
                    .max()
                    .context("sliding window missing")? as usize,
            )?
            .max(CausalDecodeD512::workspace(
                model_spec.q_heads as usize,
                capacity,
            )?)
        } else {
            Runtime::workspace(
                &model_spec,
                rows,
                capacity,
                gdn_policy,
                verification,
                Some(s),
            )?
            .max(compact_workspace)
        };
        let (attention_prefill_bytes, attention_decode_bytes, attention_verify_bytes) = if gemma {
            (0, target_workspace as u64, 0)
        } else if flint || glm {
            (0, 0, 0)
        } else {
            let attention = attention
                .as_ref()
                .context("Q38 attention specification missing")?;
            (
                if cfg!(feature = "rocm") {
                    FullAttentionOps::workspace(attention, limits(rows, capacity)?)?.bytes
                } else {
                    FullAttentionOps::preprocess_workspace(attention, limits(rows, capacity)?)?
                        .bytes
                },
                FullAttentionOps::decode_workspace(attention, 1, u32::try_from(capacity)?)?.bytes,
                Runtime::verify_workspace(
                    attention,
                    rows.min(verify_rows),
                    capacity,
                    draft_config.is_some() || mtp_split,
                )?
                .bytes,
            )
        };
        let (gdn_prefill_bytes, gdn_decode_bytes) = if flint || gemma {
            (0, 0)
        } else {
            let gdn = gdn.as_ref().context("Q38 GDN specification missing")?;
            (
                GdnOps::workspace(gdn, u32::try_from(rows)?, gdn_policy)?.bytes,
                GdnOps::workspace(gdn, 1, GdnPolicy::P2)?.bytes,
            )
        };
        let (prefill_backend, decode_backend) = if gemma {
            (
                if cfg!(feature = "cuda") {
                    "native Rust D256-window/D512"
                } else {
                    "native HIP D256-window/D512"
                },
                "GQA D256 ring split + native D512 split",
            )
        } else if flint {
            ("native d128 sliding/full", "flash decode d128")
        } else if glm {
            ("native DSA + KDA", "native DSA + KDA")
        } else if cfg!(feature = "rocm") {
            ("native HIP d256", "TCMQA d256")
        } else {
            ("native Rust d256", "TCMQA d256")
        };
        if flint || gemma {
            let elements = if gemma {
                attention_kv_stage_elements(&model_spec, rows, capacity)?
            } else {
                (512 + rows)
                    .checked_mul(kv_width as usize)
                    .context("sliding KV staging extent overflow")?
            };
            kv_scratch = Some((
                s.alloc_zeros::<bf16>(elements)?,
                s.alloc_zeros::<bf16>(elements)?,
            ));
        }
        eprintln!(
            "{}",
            serde_json::json!({
                "q38_memory_plan": budget,
                "pool_device_reading_bytes": pool_device_reading,
                "pool_sample_bytes": free,
                "mtp_attachment_planned_bytes": if reserve_mtp && !glm { crate::generate::mtp::attachment_bytes(&model_spec, capacity, rows, true)? } else { glm_mtp_bytes },
                "resident_weights_bytes": weights.bytes,
                "prefix_cache": {
                    "enabled": prefix_cache,
                    "load_wall_ms": prefix_identity_load_ms,
                    "hashed_bytes": catalog.upload_hashed_bytes.unwrap_or(0)
                },
                "persistent_state_bytes": state.bytes(),
                "kv_format": settings.kv_format.tag(),
                "kv_prefill_scratch_bytes": kv_scratch.as_ref().map_or(0,|(k,v)|(k.len()+v.len())*size_of::<bf16>()),
                "capture_checkpoint_bytes": capture_checkpoint.as_ref().map_or(0, crate::backend::gpu::engine::mixer_state::StateCheckpoint::bytes),
                "target_hidden_capture_bytes": context_rows.checked_mul(capture_row_bytes).context("capture byte count overflow")?,
                "draft_context_span_rows": context_rows,
                "draft_workspace_row_bytes": draft_row_bytes,
                "target_transaction_planned_bytes": target_transaction_bytes,
                "target_all_row_head_bytes": target_head_bytes,
                "layer_arena_bytes": arena_bytes,
                "dense_prefill_prompt_bytes": dense_prompt_bytes,
                "attention_prefill_preprocess_bytes": attention_prefill_bytes,
                "attention_prefill_lse_bytes": rows * model_spec.q_heads as usize * size_of::<f32>(),
                "attention_decode_workspace_bytes": attention_decode_bytes,
                "attention_nested_verify_workspace_bytes": attention_verify_bytes,
                "attention_prefill_backend": prefill_backend,
                "attention_decode_backend": decode_backend,
                "gdn_prefill_workspace_bytes": gdn_prefill_bytes,
                "gdn_decode_workspace_bytes": gdn_decode_bytes,
                "bound_prefill_max_rows": rows,
                "bound_decode_max_rows": 1,
                "gdn_plan": gdn_policy.identity(),
                "gdn_workspace_policy": "max_complete_prebound_plan_not_sum",
                "selection_source": "fixed"
            })
        );
        let scratch_buffer = s.alloc_zeros::<u8>(target_workspace)?;
        let peer_tail_elems = expert_setup
            .as_ref()
            .map(crate::backend::gpu::engine::moe::Setup::peer_tail_elems)
            .transpose()?
            .unwrap_or(0);
        let work = Work::new_with_peer_tail(s, &model_spec, rows, peer_tail_elems)?;
        let glm_dsa = if glm {
            Some(GlmDsaOutputs::new(rows, s)?)
        } else {
            None
        };
        let glm_hc = if glm {
            let mut runtime = HcRuntime::new(
                &device.ctx,
                s,
                crate::backend::gpu::ops::mhc::hc::glm_binding(&model_spec)?,
                model_spec.layers.len(),
                rows,
            )?;
            for (layer, weights) in glm_hc_weights.into_iter().enumerate() {
                runtime.bind_layer(layer, weights.attn, weights.ffn)?;
            }
            Some(runtime)
        } else {
            None
        };
        let flash = if glm {
            None
        } else {
            Some(Flash::new(
                s.clone(),
                rows,
                model_spec.q_heads as usize,
                model_spec.kv_heads as usize,
                model_spec.head_dim as usize,
            )?)
        };
        let logits_f32 = if flint {
            Some(s.alloc_zeros(model_spec.vocab as usize)?)
        } else {
            None
        };
        let hidden_capture = capture_layers
            .as_ref()
            .map(|ids| HiddenCapture::new(ids, &config, context_rows, s))
            .transpose()?;
        let mut engine = Self {
            #[cfg(test)]
            capture_fail_after_layer: None,
            #[cfg(test)]
            capture_fail_stage: None,
            qwen_device_prefix: false,
            forward_rows: (1..=rows.min(16)).collect(),
            graphs: if expert_setup.is_some()
                || glm
                || layer_exit.is_some()
                || model_spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2
            {
                Vec::new()
            } else {
                vec![Graph::Decode]
            },
            closure,
            graph: None,
            poisoned: false,
            spec_budget: settings.spec_budget,
            spec_graph: settings.spec_graph,
            tree_builder: settings.tree_builder,
            compare_builders: false,
            profile_rounds: false,
            runtime,
            spec: None,
            hidden_capture,
            weights,
            catalog: None,
            #[cfg(feature = "cuda")]
            dense_graphs: Vec::new(),
            state,
            capture_checkpoint,
            work,
            ops,
            blas,
            flash,
            decode: None,
            logits_f32,
            device,
            config,
            model_spec,
            capacity,
            chunk,
            workspace_rows: rows,
            trace_layer: 0,
            position: 0,
            prefix_identity,
            prefix_identity_load_ms,
            logits_cache: PrefixLogitsCache::default(),
            committed_prefix_ids: Vec::new(),
            pending_token: None,
            resident_ids_len: 0,
            last_input_kind: None,
            #[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
            diffusion_single_step: false,
            #[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
            diffusion_forced_draws: None,
            qwen: None,
            deepseek_mixer: None,
            deepseek_ffn: None,
            deepseek_engram: None,
            recurrent: None,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            diffusion: None,
            hc: glm_hc,
            glm_dsa,
            moe: None,
            moe_slots: None,
            moe_prefill: None,
            native_route: route,
            #[cfg(test)]
            moe_test_ffn: None,
            #[cfg(test)]
            flint_legacy_overflow_prefill: false,
            flint_frozen_decode_length: false,
            #[cfg(feature = "cuda")]
            mtp: None,
            #[cfg(feature = "cuda")]
            mtp_state: None,
            #[cfg(feature = "cuda")]
            mtp_epoch: 0,
            images: None,
        };
        engine.qwen = Some(Runtime::new(
            &engine,
            dir,
            catalog,
            arena,
            scratch_buffer,
            kv_scratch,
            (verification, layer_exit.map(|(last, _)| last)),
        )?);
        #[cfg(feature = "cuda")]
        if let Some(q) = engine.qwen.as_mut() {
            q.embed_source = embed_source;
        }
        engine
            .qwen
            .as_mut()
            .context("media runtime missing")?
            .media_reserved_bytes = media_bytes;
        #[cfg(feature = "cuda")]
        if flint {
            if write {
                engine.ensure_decode()?;
            } else {
                engine.bind_recorded_decode()?;
            }
        }
        if dense_prompt_bytes > 0 {
            engine.qwen.as_mut().context("Qwen runtime missing")?.prompt = Some(
                engine
                    .device
                    .stream
                    .alloc_zeros(dense_prompt_bytes / size_of::<bf16>())?,
            );
        }
        if let Some(draft) = draft {
            engine.spec = Some(Spec::new(draft, &engine)?);
            engine.bind_gdn_verify_inputs(verify_rows)?;
        }
        if let Some(setup) = expert_setup {
            setup.bind(&mut engine)?;
        }
        #[cfg(feature = "cuda")]
        if engine.spec.is_some() {
            engine.bind_invariant_arithmetic()?;
        }
        if glm {
            #[cfg(feature = "cuda")]
            {
                engine.prepare(1)?;
                engine
                    .qwen
                    .as_ref()
                    .context("GLM runtime missing")?
                    .ensure_complete()?;
                engine.closure.freeze_fixed()?;
                engine.capture_glm()?;
            }
            let manifest = &engine
                .qwen
                .as_ref()
                .context("GLM runtime missing")?
                .catalog
                .manifest;
            let (slots, admitted_rows) = crate::backend::gpu::engine::moe::Slots::load_staging(
                &engine.device,
                &engine.model_spec,
                manifest,
                dir,
                rows as u32,
                glm_mtp_bytes,
                pool_budget,
            )?;
            engine.moe_slots = Some(slots);
            engine.chunk = engine.chunk.min(admitted_rows as usize);
            #[cfg(feature = "cuda")]
            {
                engine.workspace_rows = admitted_rows as usize;
            }
            engine
                .forward_rows
                .retain(|row| *row <= admitted_rows as usize);
            engine.device.finish_upload()?;
        }
        if engine.model_spec.moe.is_some() && !glm {
            engine.declare_graphs()?;
        }
        #[cfg(feature = "rocm")]
        engine.initialize_hip_hybrid(dir, settings.draft_model.as_deref(), context_rows)?;
        #[cfg(feature = "rocm")]
        if engine.spec.is_some() {
            engine.bind_invariant_arithmetic()?;
        }
        engine.prepare(1)?;
        #[cfg(feature = "cuda")]
        if qualify_head(
            &engine.device.info.arch,
            engine.model_spec.architecture,
            mode,
            engine.spec.is_some(),
            !engine.weights.head.is_empty(),
        ) {
            let s = &engine.device.stream;
            let w = &engine.work;
            let h = engine.model_spec.hidden as usize;
            let vocab = engine.model_spec.vocab as usize;
            let stripe = vocab.min(w.x.len()).min(w.out.len());
            // Row one has the minimum alignment of any last-row input.
            let offset = if engine.workspace_rows > 1 { h } else { 0 };
            engine.blas.bind_dense_projection(
                [
                    matrix(&engine.weights.head, s, 0, vocab, h)?,
                    matrix(&w.n, s, offset, 1, h)?,
                    matrix(&w.logits, s, 0, 1, vocab)?,
                ],
                [
                    matrix(&w.x, s, 0, 1, stripe)?,
                    matrix(&w.out, s, 0, 1, stripe)?,
                ],
                engine.weights.embedding(),
                None,
                false,
                false,
            )?;
        }
        engine.prepare_prefill_plans()?;
        engine
            .qwen
            .as_ref()
            .context("Q38 runtime missing")?
            .ensure_complete()?;
        #[cfg(feature = "cuda")]
        if matches!(mode, crate::backend::gpu::engine::SetupMode::Haru) {
            engine.bind_haru_session(dir)?;
        }
        #[cfg(feature = "cuda")]
        if let Some(spec) = &engine.spec {
            let profile = crate::backend::gpu::calibrate::closure::Profile::draft(
                &spec.draft.config,
                capacity,
                context_rows,
                dir,
                settings
                    .draft_model
                    .as_deref()
                    .context("draft calibration path missing")?,
            )?;
            let key = engine.device.key.clone();
            let mut paths: Vec<_> = profile
                .linear
                .iter()
                .map(|&shape| engine.blas.choice_path(shape))
                .collect();
            paths.push(profile.path(&engine.runtime, &key)?);
            engine.closure.preflight(&paths)?;
            spec.draft
                .prepare_linears(&engine.weights.head, &mut engine.blas, &profile, write)?;
            engine.closure.finish(profile, &engine.runtime, key)?;
        } else {
            if !glm && !(flint && write) {
                engine.closure.freeze_fixed()?;
            }
        }
        if !write {
            engine.reset()?;
            engine.prepare_graphs()?;
            let captures = engine.graphs.len();
            #[cfg(feature = "cuda")]
            let captures = captures + engine.glm_graph_count();
            engine.closure.expect_captures(captures)?;
            engine.check_graphs()?;
            #[cfg(feature = "cuda")]
            engine.capture_haru_frames()?;
            engine.reset()?;
            engine.closure.ready(started)?;
        }
        Ok(engine)
    }
}

impl Runtime {
    pub(super) fn new_dsa_mixer(
        engine: &Engine,
        rows: usize,
        prefix: &str,
        catalog: &WeightCatalog,
        s: &Arc<CudaStream>,
    ) -> Result<BoundMixer> {
        let spec = crate::plan::op_contract::DsaSpec::from_model(&engine.model_spec)?;
        let full = DsaPlan::new(
            &engine.device.ctx,
            &engine.device.info,
            spec,
            u32::try_from(engine.capacity)?,
            u32::try_from(rows)?,
        )?;
        let decode = Box::new(full.for_rows(1)?);
        let prefill = PrefillPlans::bind(
            full,
            (rows, crate::plan::linear::MAX_SKINNY_ROWS.min(rows)),
            DsaPlan::for_rows,
        )?;
        let aux = |name: &str| vector(catalog.bf16(&format!("{prefix}self_attn.{name}"))?, s);
        let kv_b = matrix(
            catalog.bf16(&format!("{prefix}{}", glm5_next::GLM_DSA_KV_B_PROJ))?,
            s,
            0,
            32_768,
            512,
        )?;
        let ape = matrix(
            catalog.bf16(&format!("{prefix}{}", glm5_next::GLM_DSA_INDEX_APE))?,
            s,
            0,
            4,
            128,
        )?;
        Ok(BoundMixer::Dsa {
            q_norm: aux(glm5_next::GLM_DSA_Q_A_NORM)?,
            kv_norm: aux(glm5_next::GLM_DSA_KV_A_NORM)?,
            k_norm: aux(glm5_next::GLM_DSA_INDEX_K_NORM)?,
            k_bias: aux(glm5_next::GLM_DSA_INDEX_K_BIAS)?,
            ape,
            kv_b,
            prefill,
            decode,
        })
    }

    pub(super) fn new_flint_mixer(
        rope_module: &Option<Arc<crate::backend::gpu::CudaModule>>,
        rope_fault: Option<&crate::backend::gpu::ops::common::Fp16Fault>,
        catalog: &WeightCatalog,
        prefix: &str,
        s: &Arc<CudaStream>,
        weight: &impl Fn(&str) -> Result<Tensor<bf16, 1>>,
    ) -> Result<BoundMixer> {
        #[cfg(not(feature = "rocm"))]
        let _ = s;
        let module = rope_module.as_ref().context("Flint rope module missing")?;
        let rope_fault = rope_fault
            .context("Flint rope fault tracker missing")?
            .clone();
        let offset = catalog.bf16(&format!("{prefix}self_attn.softmax_offset"))?;
        #[cfg(feature = "cuda")]
        let sinks = offset.clone();
        #[cfg(feature = "rocm")]
        let sinks = {
            let mut sinks = s.alloc_zeros(offset.len())?;
            s.memcpy_dtod(offset, &mut sinks)?;
            sinks
        };
        Ok(BoundMixer::Flint {
            q_norm: weight("self_attn.q_norm.weight")?,
            k_norm: weight("self_attn.k_norm.weight")?,
            sinks,
            rope: module.load_function("flint_qknorm_rope_kv")?,
            nope: module.load_function("flint_qknorm_kv_nope")?,
            rope_fault,
        })
    }

    pub(super) fn new_gemma_mixer(
        engine: &Engine,
        layout: &crate::model_spec::LayerPlan,
        rows: usize,
        s: &Arc<CudaStream>,
        weight: &impl Fn(&str) -> Result<Tensor<bf16, 1>>,
    ) -> Result<BoundMixer> {
        let geometry = layout
            .geometry
            .context("Gemma 4 attention geometry missing")?;
        let full = geometry.head_dim == 512;
        let score =
            if engine.model_spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
                Score {
                    scale: 1.0,
                    window_left: layout.sliding_window.map(|window| window as usize),
                    window_right: None,
                }
            } else {
                Score::from_tokens(1.0, layout.sliding_window.map(|window| window as usize))?
            };
        let mut flash = Flash::new_with_score(
            s.clone(),
            rows,
            engine.model_spec.q_heads as usize,
            geometry.kv_heads.unwrap_or(engine.model_spec.kv_heads) as usize,
            geometry.head_dim as usize,
            score,
            engine.capacity,
        )?;
        let position_limit = if layout.sliding_window.is_some()
            && engine.model_spec.architecture != crate::model_spec::Architecture::EmbeddingGemma2
        {
            engine.state.kv_ring(layout.state_index as usize)?
        } else {
            engine.capacity - 1
        };
        flash.bind_position(&engine.work.position, position_limit)?;
        Ok(BoundMixer::Gemma {
            flash: Box::new(flash),
            q_norm: weight("self_attn.q_norm.weight")?,
            k_norm: if geometry.kv_reader {
                None
            } else {
                Some(weight("self_attn.k_norm.weight")?)
            },
            full,
        })
    }

    pub(super) fn gdn_gate_per_channel(
        mw: &crate::backend::gpu::engine::state::MixerWork,
        s: &Arc<CudaStream>,
        active_rows: usize,
        spec: &GdnSpec,
    ) -> Result<GdnGateInput> {
        Ok(GdnGateInput::PerChannel(heads(
            &mw.ab,
            s,
            0,
            active_rows,
            spec.hv,
            128,
        )?))
    }

    pub(super) fn gdn_gate_per_head(
        mw: &crate::backend::gpu::engine::state::MixerWork,
        s: &Arc<CudaStream>,
        active_rows: usize,
        spec: &GdnSpec,
    ) -> Result<GdnGateInput> {
        Ok(GdnGateInput::PerHead(matrix(
            &mw.ab,
            s,
            0,
            active_rows,
            spec.hv as usize,
        )?))
    }

    pub(super) fn new_attention_mixer<'a>(
        engine: &'a Engine,
        layout: &'a crate::model_spec::LayerPlan,
        attention: &'a Option<FullAttentionSpec>,
        weight: &'a impl Fn(&str) -> Result<Tensor<bf16, 1>>,
        kv_scratch: &'a Option<(CudaSlice<bf16>, CudaSlice<bf16>)>,
        scratch_buffer: &'a CudaSlice<u8>,
        setup: AttentionMixerSetup<'a>,
    ) -> Result<BoundMixer> {
        let (mw, mask, common, decode_limits, active_positions, (verify_rows, invariant)) = setup;
        let s = &engine.device.stream;
        let rows = engine.workspace_rows;
        let q_width = engine.model_spec.q_width;
        let kv_width = engine.model_spec.kv_heads * engine.model_spec.head_dim;
        let w = &engine.work;
        let attention = *attention
            .as_ref()
            .context("full-attention layer has no specification")?;
        let mw = mw.context("Q38 mixer work missing")?;
        let kv = &engine.state.kv[layout.state_index as usize];
        ensure!(
            kv.compact.is_some() == kv_scratch.is_some(),
            "KV format/prefill scratch mismatch at setup"
        );
        let bind = |bound: AttentionLimits, positions, compact: bool| {
            let active_rows = bound.max_rows as usize;
            let (k, v, cap) = if compact {
                (
                    &kv.k,
                    &kv.v,
                    kv.compact
                        .as_ref()
                        .context("compact cache missing")?
                        .layout
                        .ring,
                )
            } else if let Some((k, v)) = &kv_scratch {
                (k, v, engine.capacity)
            } else {
                (&kv.k, &kv.v, engine.capacity)
            };
            FullAttentionOps::prepare(
                &engine.device.ctx,
                &attention,
                bound,
                AttentionBindings {
                    compact: if compact {
                        kv.compact.as_ref().map(|c| c.view(&kv.k, &kv.v, s))
                    } else {
                        None
                    },
                    q_gate: heads(&w.qkv, s, 0, active_rows, attention.hq, 512)?,
                    k: heads(
                        &w.qkv,
                        s,
                        rows * (2 * q_width as usize),
                        active_rows,
                        attention.hkv,
                        256,
                    )?,
                    v: heads(
                        &w.qkv,
                        s,
                        rows * (2 * q_width as usize + kv_width as usize),
                        active_rows,
                        attention.hkv,
                        256,
                    )?,
                    q: TensorMut(heads(&mw.q, s, 0, active_rows, attention.hq, 256)?),
                    gate: Some(TensorMut(heads(
                        &mw.gate,
                        s,
                        0,
                        active_rows,
                        attention.hq,
                        256,
                    )?)),
                    norm_mode: crate::backend::gpu::ops::common::RmsMode::ZeroCentered,
                    k_cache: TensorMut(view(
                        k,
                        s,
                        0,
                        [attention.hkv, cap as u32, 256],
                        [(cap * 256) as u64, 256, 1],
                    )?),
                    v_cache: TensorMut(view(
                        v,
                        s,
                        0,
                        [attention.hkv, cap as u32, 256],
                        [(cap * 256) as u64, 256, 1],
                    )?),
                    core_out: TensorMut(heads(&w.attn, s, 0, active_rows, attention.hq, 256)?),
                    q_norm: weight("self_attn.q_norm.weight")?,
                    k_norm: weight("self_attn.k_norm.weight")?,
                    causal_mask: view(mask, s, 0, [64], [1])?,
                    positions,
                },
                common.clone(),
            )
        };
        let decode_limits = decode_limits.context("decode attention limits missing")?;
        let decode = bind(
            decode_limits,
            PositionBindings::Axes(view(active_positions, s, 0, [1, 3], [3, 1])?),
            kv.compact.is_some(),
        )?;
        ensure!(
            decode.workspace().bytes <= scratch_buffer.len() as u64,
            "bound decode attention exceeds Engine scratch budget"
        );
        if layout.state_index == 0 {
            eprintln!(
                "{}",
                serde_json::json!({"q38_decode_attention_plan": {
                    "segment_rows":decode.segment_rows(), "segments":decode.segments(),
                    "max_parts":decode.max_parts(), "phase1_smem_bytes":decode.phase1_smem_bytes(),
                    "phase2_smem_bytes":decode.phase2_smem_bytes(), "workspace_bytes":decode.workspace().bytes,
                    "positions":"Axes"
                }})
            );
        }
        let full_limits = limits(rows, engine.capacity)?;
        let mut linear_limits = limits(verify_rows.min(rows), engine.capacity)?;
        if Self::mtp_decode_split(&engine.model_spec) {
            linear_limits.key_chunk = decode_limits.key_chunk;
        }
        let linear_verify =
            if kv.compact.is_none() && linear_limits.key_chunk != full_limits.key_chunk {
                Some(bind(linear_limits, PositionBindings::Linear, false)?)
            } else {
                None
            };
        let text_prefill = PrefillPlans::bind(
            bind(full_limits, PositionBindings::Linear, false)?,
            (rows, verify_rows),
            |plan, rows| {
                if cfg!(feature = "rocm") && invariant {
                    bind(
                        AttentionLimits {
                            max_rows: rows,
                            ..decode_limits
                        },
                        PositionBindings::Axes(view(active_positions, s, 0, [rows, 3], [3, 1])?),
                        false,
                    )?
                    .with_single_row_segments()
                } else {
                    linear_verify.as_ref().unwrap_or(plan).for_rows(rows)
                }
            },
        )?;
        ensure!(
            text_prefill
                .small
                .iter()
                .all(|plan| plan.workspace().bytes <= scratch_buffer.len() as u64),
            "nested verify attention exceeds Engine scratch budget"
        );
        let mut axes_limits = limits(rows, engine.capacity)?;
        let decode_split = cfg!(feature = "cuda") && invariant;
        if decode_split {
            axes_limits.key_chunk = decode_limits.key_chunk;
        }
        let image_prefill = PrefillPlans::bind(
            bind(
                axes_limits,
                PositionBindings::Axes(view(active_positions, s, 0, [rows as u32, 3], [3, 1])?),
                false,
            )?,
            (rows, verify_rows),
            FullAttentionPlan::for_rows,
        )?;
        ensure!(
            !decode_split
                || image_prefill
                    .small
                    .iter()
                    .all(|plan| plan.workspace().bytes <= scratch_buffer.len() as u64),
            "nested axes attention exceeds Engine scratch budget"
        );
        #[cfg(feature = "cuda")]
        let compact_small = if kv.compact.is_some() {
            let plans = PrefillPlans::bind(
                bind(linear_limits, PositionBindings::Linear, true)?,
                (verify_rows.min(rows), verify_rows),
                FullAttentionPlan::for_rows,
            )?;
            ensure!(
                plans
                    .small
                    .iter()
                    .all(|plan| plan.workspace().bytes <= scratch_buffer.len() as u64),
                "nested compact attention exceeds Engine scratch budget"
            );
            Some(plans)
        } else {
            None
        };
        Ok(BoundMixer::Attention {
            image_prefill,
            text_prefill,
            #[cfg(feature = "cuda")]
            compact_small,
            decode: Box::new(decode),
        })
    }
}

#[cfg(feature = "rocm")]
impl Runtime {
    pub(super) fn bind_dsa_linear() -> Result<(&'static str, usize)> {
        anyhow::bail!("HIP DSA projections are not bound")
    }

    pub(super) fn bind_flint_linear() -> Result<(&'static str, usize)> {
        anyhow::bail!("Flint FP8 mixer binding is unsupported")
    }

    pub(super) fn bind_gemma_linear() -> Result<(&'static str, usize)> {
        anyhow::bail!("HIP Gemma FP8 projections are not bound")
    }

    pub(super) fn bind_attention_linear(
        layer: &Layer,
        ops: &crate::backend::gpu::ops::linear::Fp8Ops,
        input: Tensor<bf16, 2>,
        work: &Work,
        stream: &Arc<CudaStream>,
        shape: (usize, usize, usize, usize),
        invariant: bool,
    ) -> Result<(&'static str, usize)> {
        let (rows, q_width, kv_width, extent) = shape;
        for (role, width, offset) in [
            (glm5_next::GLM_ATTN_Q_PROJ, 2 * q_width, 0),
            (glm5_next::GLM_ATTN_K_PROJ, kv_width, extent * 2 * q_width),
            (
                glm5_next::GLM_ATTN_V_PROJ,
                kv_width,
                extent * (2 * q_width + kv_width),
            ),
        ] {
            layer.linear.bind_call(
                ops,
                role,
                input,
                &TensorMut(matrix(&work.qkv, stream, offset, rows, width)?),
                invariant,
            )?;
        }
        Ok((glm5_next::GLM_ATTN_O_PROJ, q_width))
    }

    pub(super) fn bind_gdn_linear(
        &self,
        layer: &Layer,
        ops: &crate::backend::gpu::ops::linear::Fp8Ops,
        input: Tensor<bf16, 2>,
        work: &Work,
        call: (
            &crate::backend::gpu::engine::state::MixerWork,
            &Arc<CudaStream>,
            usize,
            usize,
            bool,
        ),
    ) -> Result<(&'static str, usize)> {
        let (mixer, stream, rows, extent, invariant) = call;
        let spec = self.gdn.as_ref().context("HIP GDN shape missing")?;
        let value = (spec.hv * spec.dv) as usize;
        let heads = spec.hv as usize;
        for (role, buffer, width, offset) in [
            (
                "linear_attn.in_proj_qkv.weight",
                &work.qkv,
                spec.conv_dim()? as usize,
                0,
            ),
            ("linear_attn.in_proj_z.weight", &mixer.gate, value, 0),
            ("linear_attn.in_proj_a.weight", &mixer.ab, heads, 0),
            (
                "linear_attn.in_proj_b.weight",
                &mixer.ab,
                heads,
                extent * heads,
            ),
        ] {
            layer.linear.bind_call(
                ops,
                role,
                input,
                &TensorMut(matrix(buffer, stream, offset, rows, width)?),
                invariant,
            )?;
        }
        Ok(("linear_attn.out_proj.weight", value))
    }
}
