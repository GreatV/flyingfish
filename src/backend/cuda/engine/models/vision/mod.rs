//! Vision weights, patch/position preparation, and image-feature splice for Engine.
pub(crate) mod binder;
#[cfg(feature = "cuda")]
pub(crate) mod binder_sm90;
pub(crate) mod flux2_vae;
#[cfg(feature = "cuda")]
#[path = "../../../hi3d.rs"]
pub(crate) mod hi3d;
#[cfg(feature = "cuda")]
#[path = "../../../idol.rs"]
pub(crate) mod idol;
#[cfg(feature = "cuda")]
#[path = "../../../pixal3d_conditioning.rs"]
pub(crate) mod pixal3d_conditioning;

use self::flux2_vae::Flux2VaeConfig;
use crate::backend::cuda::Device;
use crate::backend::cuda::engine::contracts::Scratch;
use crate::backend::cuda::engine::contracts::Tensor;
use crate::backend::cuda::engine::contracts::TensorMut;
use crate::backend::cuda::engine::contracts::dense_layout;
use crate::backend::cuda::engine::cubin;
use crate::backend::cuda::engine::models::vision::binder::PatchGrid;
use crate::backend::cuda::engine::models::vision::binder::PatchPacking;
use crate::backend::cuda::engine::models::vision::binder::VisionAttnBindings;
use crate::backend::cuda::engine::models::vision::binder::VisionAttnOps;
use crate::backend::cuda::engine::models::vision::binder::VisionAttnPlan;
use crate::backend::cuda::engine::models::vision::binder::VisionMergerBindings;
use crate::backend::cuda::engine::models::vision::binder::VisionMergerOps;
use crate::backend::cuda::engine::models::vision::binder::VisionMergerPlan;
use crate::backend::cuda::engine::models::vision::binder::VisionSpec;
use crate::backend::cuda::ops::attention::flash::Flash;
use crate::backend::cuda::ops::attention::flash::Query;
use crate::backend::cuda::ops::attention::flash::Score;
use crate::backend::cuda::ops::attention::flash::Shape;
use crate::backend::cuda::ops::blas::Blas;
use crate::backend::cuda::ops::common::CommonOpsRef;
use crate::backend::cuda::ops::common::GeluMode;
use crate::backend::cuda::ops::common::RmsMode;
use crate::backend::cuda::ops::common::RmsOptions;
use crate::backend::cuda::ops::common::flat;
use crate::backend::cuda::ops::common::grid;
use crate::backend::cuda::ops::linear::ClippedLinear;
use crate::backend::cuda::ops::linear::LinearBiasMode;
use crate::backend::cuda::ops::linear::LinearWeightRef;
use crate::backend::cuda::ops::linear::disjoint;
use crate::backend::cuda::weights::WeightCatalog;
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

pub(in crate::backend::cuda::engine) use self::io::{
    EncodedImages, VisionIo, dense, dense_at, stage_view,
};
pub(in crate::backend::cuda::engine) use self::tower_axial::{AxialRequest, AxialTower};
pub(in crate::backend::cuda::engine) use self::tower_layernorm::{
    LayerNormRequest, LayerNormTower, record,
};
pub(in crate::backend::cuda::engine) use self::tower_unified::{UnifiedRequest, UnifiedTower};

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

pub(in crate::backend::cuda::engine) enum VisionRuntime {
    LayerNorm(Box<LayerNormTower>),
    Axial(Box<AxialTower>),
    Unified(Box<UnifiedTower>),
}

pub(in crate::backend::cuda::engine) enum VisionRequest {
    LayerNorm(Box<LayerNormRequest>),
    Axial(Box<AxialRequest>),
    Unified(Box<UnifiedRequest>),
}

impl VisionRuntime {
    pub(in crate::backend::cuda::engine) fn request_bytes(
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

    pub(in crate::backend::cuda::engine) fn from_catalog(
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
            Ok(Self::LayerNorm(Box::new(LayerNormTower::from_catalog(
                model, catalog, device, common,
            )?)))
        }
    }

    pub(in crate::backend::cuda::engine) fn prepare(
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

    pub(in crate::backend::cuda::engine) fn encode(
        &self,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        request: VisionRequest,
        trace: Option<&mut crate::tools::trace::Trace>,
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
