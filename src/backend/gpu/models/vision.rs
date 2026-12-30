//! Vision weights, patch/position preparation, and image-feature splice for Engine.
pub(crate) mod binder;
#[cfg(feature = "cuda")]
pub(crate) mod binder_sm90;
pub(crate) mod flux2_vae;
#[cfg(feature = "cuda")]
pub(crate) mod hi3d;
#[cfg(feature = "cuda")]
pub(crate) mod idol;
#[cfg(feature = "cuda")]
pub(crate) mod pixal3d_conditioning;

use self::flux2_vae::Flux2VaeConfig;
use crate::backend::gpu::Device;
use crate::backend::gpu::contracts::Scratch;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::contracts::dense_layout;
use crate::backend::gpu::cubin;
use crate::backend::gpu::models::vision::binder::PatchGrid;
use crate::backend::gpu::models::vision::binder::PatchPacking;
use crate::backend::gpu::models::vision::binder::VisionAttnBindings;
use crate::backend::gpu::models::vision::binder::VisionAttnOps;
use crate::backend::gpu::models::vision::binder::VisionAttnPlan;
use crate::backend::gpu::models::vision::binder::VisionMergerBindings;
use crate::backend::gpu::models::vision::binder::VisionMergerOps;
use crate::backend::gpu::models::vision::binder::VisionMergerPlan;
use crate::backend::gpu::models::vision::binder::VisionSpec;
use crate::backend::gpu::ops::attention::flash::Flash;
use crate::backend::gpu::ops::attention::flash::Query;
use crate::backend::gpu::ops::attention::flash::Score;
use crate::backend::gpu::ops::attention::flash::Shape;
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::common::CommonOpsRef;
use crate::backend::gpu::ops::common::GeluMode;
use crate::backend::gpu::ops::common::RmsMode;
use crate::backend::gpu::ops::common::RmsOptions;
use crate::backend::gpu::ops::common::flat;
use crate::backend::gpu::ops::common::grid;
use crate::backend::gpu::ops::linear::ClippedLinear;
use crate::backend::gpu::ops::linear::LinearBiasMode;
use crate::backend::gpu::ops::linear::LinearWeightRef;
use crate::backend::gpu::ops::linear::disjoint;
use crate::backend::gpu::weights::WeightCatalog;
use crate::backend::gpu::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, PushKernelArg,
};
use crate::media::vision_input::ImageGrid;
use crate::media::vision_input::MultimodalInput;
use crate::media::vision_input::PositionPlan;
use crate::media::vision_input::SpliceRange;
use crate::media::vision_input::VisionPositions;
use crate::model_spec::Architecture;
use crate::model_spec::ModelSpec;
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use std::{mem::size_of, sync::Arc};

#[cfg(test)]
const HIDDEN: u32 = 1152;
const CANONICAL_VISION_ROWS: usize = 4096;
#[cfg(test)]
const PATCH: u32 = 1536;
#[cfg(test)]
const OUTPUT: u32 = 5120;

#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
use cuda as backend;
#[cfg(feature = "rocm")]
mod hip;
#[cfg(feature = "rocm")]
use hip as backend;
mod dino;
mod flux2_vae_encoder;
mod io;
mod tower_axial;
mod tower_layernorm;
mod tower_unified;
mod weights;

pub use self::dino::{DinoV3Encoder, DinoV3Output, DinoV3Workspace, VisionEncoderConfig};
#[cfg(feature = "cuda")]
pub use self::dino::{TrellisConditioningStages, TrellisImageConditioner};
pub use self::flux2_vae_encoder::{Flux2VaeEncoder, Flux2VaeOutput, Flux2VaeWorkspace};

pub(in crate::backend::gpu) use self::io::{EncodedImages, VisionIo, dense, dense_at, stage_view};
pub(in crate::backend::gpu) use self::tower_axial::{AxialRequest, AxialTower};
pub(in crate::backend::gpu) use self::tower_layernorm::{LayerNormRequest, LayerNormTower, record};
pub(in crate::backend::gpu) use self::tower_unified::{UnifiedRequest, UnifiedTower};

#[cfg(all(test, feature = "cuda"))]
use self::backend::DinoEncoderStorage;
#[cfg(feature = "cuda")]
use self::dino::VisionEncoderTap;
use self::dino::{DinoEncoder, DinoScalar, DinoWorkspace, dino_tensor_cast};
use self::io::{
    PatchPositionBindings, SegmentPack, VisionEmbedOps, VisionGeometry, split_projection_views,
};
#[cfg(test)]
use self::io::{PositionInputs, splice_bounds};
use self::tower_layernorm::BilinearTables;
#[cfg(all(test, feature = "cuda"))]
use self::tower_layernorm::{BlockRun, BlockStage, SplitStage};
#[cfg(test)]
use self::tower_layernorm::{VisionPackings, check_vision_budget, prefix_bytes, tower_bytes};
use self::weights::SafetensorsLoader;
use self::weights::{
    AffineWeights, BiasedWeight, BlockWeights, QkvWeights, UnbiasedWeight, VisionWeights,
    load_affine_weights, load_biased_weight,
};
#[cfg(all(test, feature = "cuda"))]
use self::weights::{MergerWeights, QkvSplit, WindowMergerWeights};

pub(in crate::backend::gpu) enum VisionRuntime {
    LayerNorm(Box<LayerNormTower>),
    Axial(Box<AxialTower>),
    Unified(Box<UnifiedTower>),
}

pub(in crate::backend::gpu) enum VisionRequest {
    LayerNorm(Box<LayerNormRequest>),
    Axial(Box<AxialRequest>),
    Unified(Box<UnifiedRequest>),
}

impl VisionRuntime {
    pub(in crate::backend::gpu) fn request_bytes(
        model: &ModelSpec,
        input: &MultimodalInput<'_>,
        capacity: usize,
        trace: bool,
    ) -> Result<usize> {
        if model.vision.as_ref().is_some_and(|v| v.unified.is_some()) {
            let plan = input.validate(model, capacity)?;
            let v = model
                .vision
                .as_ref()
                .context("vision configuration missing")?;
            return UnifiedTower::request_bytes(v, &plan);
        }
        if model.vision.as_ref().is_some_and(|v| v.axial.is_some()) {
            AxialTower::request_bytes(
                model
                    .vision
                    .as_ref()
                    .context("vision configuration missing")?,
                input,
                &input.validate(model, capacity)?,
            )
        } else {
            LayerNormTower::request_bytes(model, input, capacity, trace)
        }
    }

    pub(in crate::backend::gpu) fn from_catalog(
        model: &ModelSpec,
        catalog: &mut WeightCatalog,
        device: &Device,
        common: CommonOpsRef,
    ) -> Result<Self> {
        if model.vision.as_ref().is_some_and(|v| v.unified.is_some()) {
            return Ok(Self::Unified(Box::new(UnifiedTower::from_catalog(
                model
                    .vision
                    .as_ref()
                    .context("vision configuration missing")?,
                catalog,
                device,
                common,
            )?)));
        }
        if model.vision.as_ref().is_some_and(|v| v.axial.is_some()) {
            let (tower, projection) =
                if model.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
                    ("vision_tower", "embed_vision.embedding_projection.weight")
                } else {
                    (
                        "model.vision_tower",
                        "model.embed_vision.embedding_projection.weight",
                    )
                };
            Ok(Self::Axial(Box::new(AxialTower::from_catalog(
                model
                    .vision
                    .as_ref()
                    .context("vision configuration missing")?,
                catalog,
                device,
                common,
                tower,
                projection,
            )?)))
        } else {
            Self::ensure_layer_norm_supported(model, &device.info.arch)?;
            Ok(Self::LayerNorm(Box::new(LayerNormTower::from_catalog(
                model, catalog, device, common,
            )?)))
        }
    }

    pub(in crate::backend::gpu) fn ensure_layer_norm_supported(
        model: &ModelSpec,
        arch: &crate::backend::setup::DeviceArchitecture,
    ) -> Result<()> {
        ensure!(
            !arch.fp16_stored_half(),
            "standalone {} vision requires native BF16 support; device architecture {arch} uses FP16 stored half and has no calibrated standalone vision gate yet",
            match model.architecture {
                Architecture::MiniCpmV47 => "MiniCPM-V",
                _ => "Qwen",
            }
        );
        Ok(())
    }

    pub(in crate::backend::gpu) fn prepare(
        &self,
        device: &Device,
        blas: &mut Blas,
        input: &MultimodalInput<'_>,
        positions: PositionPlan,
        reserve: usize,
        trace: bool,
    ) -> Result<VisionRequest> {
        match self {
            Self::LayerNorm(tower) => Ok(VisionRequest::LayerNorm(Box::new(
                tower.prepare(device, blas, input, positions, reserve, trace)?,
            ))),
            Self::Axial(tower) => Ok(VisionRequest::Axial(Box::new(
                tower.prepare(device, blas, input, positions, reserve)?,
            ))),
            Self::Unified(tower) => Ok(VisionRequest::Unified(Box::new(
                tower.prepare(device, blas, input, positions)?,
            ))),
        }
    }

    #[cfg(feature = "cuda")]
    pub(in crate::backend::gpu) fn encode_per_image(
        &self,
        (device, blas): (&Device, &mut Blas),
        input: &MultimodalInput<'_>,
        positions: PositionPlan,
        reserve: usize,
    ) -> Result<EncodedImages> {
        let Self::LayerNorm(tower) = self else {
            bail!("per-image vision requires a LayerNorm tower");
        };
        tower.encode_per_image((device, blas), input, positions, reserve)
    }

    pub(in crate::backend::gpu) fn encode(
        &self,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        request: VisionRequest,
        trace: Option<&mut crate::format::trace::Trace>,
    ) -> Result<EncodedImages> {
        match (self, request) {
            (Self::LayerNorm(tower), VisionRequest::LayerNorm(request)) => {
                tower.encode(stream, blas, *request, trace)
            }
            (Self::Axial(tower), VisionRequest::Axial(request)) => {
                tower.encode(stream, blas, *request, trace)
            }
            (Self::Unified(tower), VisionRequest::Unified(request)) => {
                tower.encode(stream, blas, *request, trace)
            }
            _ => bail!("vision request belongs to a different tower"),
        }
    }
}

#[cfg(test)]
mod tests;
