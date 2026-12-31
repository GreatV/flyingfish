use super::norm_mode;
use crate::backend::gpu::contracts::Scratch;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::contracts::view;
use crate::backend::gpu::cubin;
use crate::backend::gpu::ops::attention::d256::FullAttentionOps;
use crate::backend::gpu::ops::attention::d256::FullAttentionPlan;
use crate::backend::gpu::ops::attention::decode::CausalDecodeD512;
use crate::backend::gpu::ops::attention::decode::RingDecode;
use crate::backend::gpu::ops::attention::dsa::DsaPlan;
use crate::backend::gpu::ops::attention::flash::Flash;
use crate::backend::gpu::ops::common::CommonOpsRef;
use crate::backend::gpu::ops::common::RmsMode;
use crate::backend::gpu::ops::gdn::GdnBindings;
use crate::backend::gpu::ops::gdn::GdnConvWeights;
use crate::backend::gpu::ops::gdn::GdnDecayWeights;
use crate::backend::gpu::ops::gdn::GdnOps;
use crate::backend::gpu::ops::gdn::GdnPlan;
use crate::backend::gpu::ops::linear::BoundFfn;
use crate::backend::gpu::ops::linear::LayerLinearPlan;
use crate::backend::gpu::ops::linear::LinearWeightRef;
use crate::backend::gpu::weights::StoredTensor;
use crate::backend::gpu::weights::WeightCatalog;
use crate::backend::gpu::{CudaFunction, DevicePtr};
use crate::format::checkpoint::manifest::glm5_next;
use crate::model_spec::Mixer;
use crate::plan::gdn::GdnPolicy;
use crate::plan::linear::LayerDequantPlan;
use crate::plan::op_contract::AttentionLimits;
use crate::plan::op_contract::ExecutionPhase;
use crate::plan::op_contract::FullAttentionSpec;
use crate::plan::op_contract::GdnSpec;
use std::collections::BTreeSet;

use super::*;

pub(in crate::backend::gpu::engine::models) struct GemmaOps {
    pub(super) scaled_embed: CudaFunction,
    pub(super) softcap: CudaFunction,
    pub(super) softcap_argmax: CudaFunction,
    pub(super) gated_activation: crate::backend::gpu::ops::common::SiluMul,
    pub(super) rope: CudaFunction,
    pub(super) ring_decode: RingDecode,
    pub(super) causal_decode_d512: CausalDecodeD512,
    pub(super) shared_rope: CudaFunction,
    pub(super) branch_add: CudaFunction,
    pub(super) branch_add_vec: CudaFunction,
    pub(super) branch_add_vec_decode: bool,
    pub(super) rope_tables: [CudaSlice<bf16>; 2],
    pub(super) embedding_projection: Option<(Tensor<bf16, 2>, CudaFunction)>,
    pub(super) embedding_normalize: Option<CudaFunction>,
    pub(super) ple: Option<PerLayerInputs>,
    #[cfg(test)]
    pub(super) logits: CudaSlice<bf16>,
    #[cfg(test)]
    pub(super) mlp_activation: CudaSlice<bf16>,
}
pub(super) struct PerLayerInputs {
    pub(super) combine: CudaFunction,
    pub(super) table: Option<Tensor<bf16, 2>>,
    pub(super) projection: Tensor<bf16, 2>,
    pub(super) norm: Tensor<bf16, 1>,
    pub(super) inputs: CudaSlice<bf16>,
    pub(super) gate_rows_per_block: u32,
    pub(super) gate_decode_fused: bool,
}
pub(super) fn attention_kv_stage_elements(
    model: &crate::model_spec::ModelSpec,
    rows: usize,
    capacity: usize,
) -> Result<usize> {
    if model.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
        return model.layers.iter().try_fold(0usize, |largest, layer| {
            let geometry = layer.geometry.context("attention KV geometry missing")?;
            let width = (geometry.kv_heads.unwrap_or(model.kv_heads) as usize)
                .checked_mul(geometry.head_dim as usize)
                .context("KV staging width overflow")?;
            capacity
                .checked_mul(width)
                .map(|n| largest.max(n))
                .context("KV staging extent overflow")
        });
    }
    model.layers.iter().try_fold(0usize, |largest, layer| {
        let Some(window) = layer.sliding_window else {
            return Ok(largest);
        };
        let geometry = layer.geometry.context("sliding KV geometry missing")?;
        let width = (geometry.kv_heads.unwrap_or(model.kv_heads) as usize)
            .checked_mul(geometry.head_dim as usize)
            .context("KV staging width overflow")?;
        (window as usize)
            .checked_add(rows)
            .and_then(|n| n.checked_mul(width))
            .map(|n| largest.max(n))
            .context("KV staging extent overflow")
    })
}
pub(in crate::backend::gpu::engine) struct Runtime {
    pub(super) attention: Option<FullAttentionSpec>,
    pub(super) gdn: Option<GdnSpec>,
    pub(super) gemma: Option<GemmaOps>,
    pub(super) checkpoint_dir: PathBuf,
    pub(super) vision: Option<crate::backend::gpu::models::vision::VisionRuntime>,
    pub(super) vision_bytes: usize,
    pub(super) media_reserved_bytes: usize,
    pub(super) audio: Option<crate::backend::gpu::models::audio::AudioRuntime>,
    pub(super) image_blocks: Option<CudaSlice<u32>>,
    #[cfg(test)]
    pub(in crate::backend::gpu::engine) audio_encode_calls: usize,
    #[cfg(test)]
    pub(in crate::backend::gpu::engine) vision_encode_calls: usize,
    #[cfg(test)]
    pub(in crate::backend::gpu::engine) glm_calls: Option<std::cell::RefCell<Vec<[usize; 10]>>>,
    pub(super) positions: CudaSlice<i32>,
    pub(super) active_positions: CudaSlice<i32>,
    pub(super) gather_positions: CudaFunction,
    pub(super) catalog: WeightCatalog,
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(super) dense_graphs: Vec<CudaGraph>,
    pub(super) arena: Option<CudaSlice<u8>>,
    pub(in crate::backend::gpu::engine) scratch: CudaSlice<u8>,
    pub(super) kv_scratch: Option<(CudaSlice<bf16>, CudaSlice<bf16>)>,
    pub(in crate::backend::gpu::engine) prompt: Option<CudaSlice<bf16>>,
    /// Haru's conversation on this backbone, bound by `Engine::load_haru` inside the load.
    #[cfg(feature = "cuda")]
    pub(in crate::backend::gpu::engine) haru:
        Option<crate::backend::gpu::engine::models::haru::Session>,
    pub(super) mask: CudaSlice<u64>,
    pub(super) layers: Vec<Layer>,
    pub(super) head: Option<LinearWeightRef>,
    pub(super) common: CommonOpsRef,
    #[cfg(feature = "cuda")]
    pub(super) joint:
        Option<crate::backend::gpu::engine::models::clef_flash::joint_schema::JointWeights>,
    pub(super) advance: CudaFunction,
    pub(super) prepared: BTreeSet<u32>,
    pub(in crate::backend::gpu::engine) nvfp4_buckets: Nvfp4Buckets,
    pub(super) split_nvfp4: bool,
    pub(super) workspace_rows: u32,
    #[cfg(feature = "cuda")]
    pub(super) verify_rows: usize,
    pub(in crate::backend::gpu::engine) layer_exit: Option<usize>,
    #[cfg(feature = "cuda")]
    pub(in crate::backend::gpu::engine) embed_source:
        Option<(std::path::PathBuf, String, u64, [usize; 2])>,
}

pub(super) struct Layer {
    #[cfg(feature = "cuda")]
    pub(super) mixer_format: crate::model_spec::LinearFormat,
    pub(super) linear: LayerLinearPlan,
    pub(super) ffn: BoundFfn,
    pub(super) native: Option<NativeFfn>,
    pub(super) input_norm: Tensor<bf16, 1>,
    pub(super) post_norm: Tensor<bf16, 1>,
    pub(super) pre_ffn_norm: Option<Tensor<bf16, 1>>,
    pub(super) post_ffn_norm: Option<Tensor<bf16, 1>>,
    pub(super) post_ple_norm: Option<Tensor<bf16, 1>>,
    pub(super) layer_scalar: Option<Tensor<bf16, 1>>,
    pub(super) produces_next_norm: bool,
    pub(super) mixer: BoundMixer,
}
pub(super) struct NativeFfn {
    #[cfg(test)]
    pub(super) wrong_route: bool,
    pub(super) slot_layer: u32,
    pub(super) plans: Vec<crate::backend::gpu::ops::moe::decode::NativeMoe>,
    pub(super) pointers: CudaSlice<u64>,
    pub(super) valid: CudaSlice<u32>,
    pub(super) _bias: CudaSlice<u8>,
    #[cfg(feature = "cuda")]
    pub(super) graphs: Option<(CudaGraph, CudaGraph)>,
}
impl NativeFfn {
    fn new(
        engine: &Engine,
        catalog: &WeightCatalog,
        layer: usize,
        ffn: &BoundFfn,
        rows: usize,
        route: Option<&crate::backend::gpu::ops::moe::route::RouteHandles>,
    ) -> Result<Option<Self>> {
        use crate::backend::gpu::ops::moe::decode::NativeMoe;
        use crate::backend::gpu::ops::moe::decode::NativeMoeGeometry;
        use crate::backend::gpu::ops::moe::decode::NativeMoeWeights;
        let BoundFfn::Native { router, shared } = ffn else {
            return Ok(None);
        };
        let route = route.context("native MoE route handles missing")?;
        let spec = &engine.model_spec;
        let moe = spec.moe.context("native MoE specification missing")?;
        let glm = spec
            .glm5_next
            .as_ref()
            .context("GLM configuration missing")?;
        let stream = &engine.device.stream;
        let experts = moe.experts as usize;
        let name = format!(
            "model.language_model.layers.{layer}.{}",
            glm5_next::GLM_MLP_SCORE_BIAS
        );
        let geometry = crate::experts::catalogue::ExpertGeometry::from_model(spec)?;
        let slot_layer = u32::try_from(layer)?
            .checked_sub(geometry.first_layer)
            .context("native expert layer precedes first routed layer")?;
        let entry = catalog
            .manifest
            .entries
            .get(&name)
            .context("native router bias manifest missing")?;
        ensure!(
            entry.dtype == safetensors::Dtype::F32 && entry.shape == [experts],
            "native router bias requires FP32 [experts]"
        );
        let StoredTensor::Bytes(source) = catalog
            .tensors
            .get(&name)
            .context("native router bias not uploaded")?
        else {
            anyhow::bail!("native router bias storage is not FP32 bytes");
        };
        let mut bias = stream.alloc_zeros::<u8>(rows * experts * 4)?;
        for row in 0..rows {
            stream.memcpy_dtod(
                source,
                &mut bias.slice_mut(row * experts * 4..(row + 1) * experts * 4),
            )?;
        }
        let pointers = stream.alloc_zeros::<u64>(experts * 6)?;
        let valid = stream.alloc_zeros::<u32>(experts)?;
        let mut plans = Vec::with_capacity(rows);
        for count in 1..=rows {
            let (bias_ptr, _guard) = bias.device_ptr(stream);
            let bias_view = unsafe {
                Tensor::new(
                    bias_ptr,
                    [count as u32, moe.experts],
                    [u64::from(moe.experts), 1],
                    (count * experts * 4) as u64,
                )?
            };
            plans.push(NativeMoe::new(
                &engine.device.ctx,
                stream,
                NativeMoeGeometry {
                    hidden: spec.hidden,
                    intermediate: moe.expert_intermediate,
                    experts: moe.experts,
                    top_k: moe.experts_per_tok,
                    scaling: glm.routed_scaling_factor,
                    limit: glm.swiglu_limit,
                },
                NativeMoeWeights {
                    router: *router,
                    bias: bias_view,
                    slots: view(&pointers, stream, 0, [moe.experts, 6], [6, 1])?,
                    valid: view(&valid, stream, 0, [moe.experts], [1])?,
                    shared: **shared,
                },
                count as u32,
                route,
            )?);
        }
        Ok(Some(Self {
            #[cfg(test)]
            wrong_route: false,
            slot_layer,
            plans,
            pointers,
            valid,
            _bias: bias,
            #[cfg(feature = "cuda")]
            graphs: None,
        }))
    }

    pub(super) fn service_tier(
        &mut self,
        stream: &Arc<CudaStream>,
        rows: usize,
        slots: &mut crate::backend::gpu::engine::moe::Slots,
    ) -> Result<usize> {
        let plan = self
            .plans
            .get(rows.checked_sub(1).context("empty native MoE step")?)
            .context("native MoE rows outside setup closure")?;
        let (ids, weights) = plan.read_route(stream)?;
        let resolved = slots.resolve_native(self.slot_layer, &ids, &weights)?;
        slots.wait_refill(stream)?;
        let (pointers, valid) = slots.native_dispatch(self.slot_layer)?;
        #[cfg(test)]
        let pointers = {
            let mut pointers = pointers;
            if self.wrong_route {
                let destination = ids[0] as usize * 6;
                let source = ids[1] as usize * 6;
                ensure!(
                    destination != source,
                    "native wrong-route control needs distinct experts"
                );
                let replacement: Vec<_> = pointers[source..source + 6].to_vec();
                pointers[destination..destination + 6].copy_from_slice(&replacement);
            }
            pointers
        };
        stream.memcpy_htod(&pointers, &mut self.pointers)?;
        stream.memcpy_htod(&valid, &mut self.valid)?;
        Ok(resolved)
    }
}
pub(super) enum BoundMixer {
    Attention {
        image_prefill: PrefillPlans<FullAttentionPlan>,
        text_prefill: PrefillPlans<FullAttentionPlan>,
        decode: Box<FullAttentionPlan>,
        #[cfg(feature = "cuda")]
        compact_small: Option<PrefillPlans<FullAttentionPlan>>,
    },
    Gemma {
        flash: Box<Flash>,
        q_norm: Tensor<bf16, 1>,
        k_norm: Option<Tensor<bf16, 1>>,
        full: bool,
    },
    Gdn {
        norm: Tensor<bf16, 1>,
        prefill: PrefillPlans<GdnPlan>,
        verify: Vec<GdnPlan>,
        replay: Vec<GdnPlan>,
        decode: Box<GdnPlan>,
    },
    Dsa {
        q_norm: Tensor<bf16, 1>,
        kv_norm: Tensor<bf16, 1>,
        k_norm: Tensor<bf16, 1>,
        k_bias: Tensor<bf16, 1>,
        ape: Tensor<bf16, 2>,
        kv_b: Tensor<bf16, 2>,
        prefill: PrefillPlans<DsaPlan>,
        decode: Box<DsaPlan>,
    },
    Flint {
        q_norm: Tensor<bf16, 1>,
        k_norm: Tensor<bf16, 1>,
        sinks: CudaSlice<bf16>,
        rope: CudaFunction,
        nope: CudaFunction,
        rope_fault: crate::backend::gpu::ops::common::Fp16Fault,
    },
}
/// Prebound logical extents for MTP verify/replay. All plans share the Engine's
/// existing allocations; projection offsets remain based on workspace_rows.
pub(super) struct PrefillPlans<T> {
    pub(super) full: Box<T>,
    pub(super) small: Vec<T>,
    pub(super) max_rows: usize,
}
/// Either a prebound plan borrowed as-is or a plan narrowed at dispatch.
pub(super) enum Narrowed<'a, T> {
    Borrowed(&'a T),
    Owned(T),
}
impl<T> std::ops::Deref for Narrowed<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        match self {
            Narrowed::Borrowed(plan) => plan,
            Narrowed::Owned(plan) => plan,
        }
    }
}
impl<T> PrefillPlans<T> {
    pub(super) fn bind(
        full: T,
        bounds: (usize, usize),
        narrow: impl Fn(&T, u32) -> Result<T>,
    ) -> Result<Self> {
        let (max_rows, small_rows) = bounds;
        ensure!(
            max_rows > 0 && (1..=crate::plan::linear::MAX_SKINNY_ROWS).contains(&small_rows),
            "prefill plan max_rows={max_rows} small_rows={small_rows} exceeds its binding"
        );
        let small = (1..=small_rows.min(max_rows))
            .map(|rows| narrow(&full, rows as u32))
            .collect::<Result<_>>()?;
        Ok(Self {
            full: Box::new(full),
            small,
            max_rows,
        })
    }
    /// Declared small extents borrow prebound plans; larger sizes narrow at dispatch.
    pub(super) fn select(
        &self,
        rows: usize,
        narrow: &dyn Fn(&T, u32) -> Result<T>,
    ) -> Result<Narrowed<'_, T>> {
        ensure!(
            rows > 0 && rows <= self.max_rows,
            "prefill rows outside binding"
        );
        if let Some(small) = self.small.get(rows - 1) {
            return Ok(Narrowed::Borrowed(small));
        }
        Ok(Narrowed::Owned(narrow(&self.full, rows as u32)?))
    }
}
pub(in crate::backend::gpu::engine) fn matrix(
    b: &CudaSlice<bf16>,
    s: &Arc<CudaStream>,
    offset: usize,
    rows: usize,
    width: usize,
) -> Result<Tensor<bf16, 2>> {
    view(
        b,
        s,
        offset,
        [u32::try_from(rows)?, u32::try_from(width)?],
        [width as u64, 1],
    )
}
pub(in crate::backend::gpu::engine) fn heads(
    b: &CudaSlice<bf16>,
    s: &Arc<CudaStream>,
    offset: usize,
    rows: usize,
    h: u32,
    d: u32,
) -> Result<Tensor<bf16, 3>> {
    view(
        b,
        s,
        offset,
        [u32::try_from(rows)?, h, d],
        [u64::from(h) * u64::from(d), u64::from(d), 1],
    )
}
pub(in crate::backend::gpu::engine) fn vector(
    b: &CudaSlice<bf16>,
    s: &Arc<CudaStream>,
) -> Result<Tensor<bf16, 1>> {
    view(b, s, 0, [u32::try_from(b.len())?], [1])
}
pub(in crate::backend::gpu::engine) fn scratch(b: &CudaSlice<u8>, s: &Arc<CudaStream>) -> Scratch {
    let (ptr, _read) = b.device_ptr(s);
    Scratch {
        ptr,
        bytes: b.len() as u64,
    }
}
pub(in crate::backend::gpu::engine) fn limits(
    rows: usize,
    capacity: usize,
) -> Result<AttentionLimits> {
    ensure!(capacity >= 32, "Q38 attention capacity must be at least 32");
    Ok(AttentionLimits {
        max_rows: u32::try_from(rows)?,
        capacity: u32::try_from(capacity)?,
        key_chunk: 256.min((capacity / 32 * 32) as u32),
        causal: 1,
    })
}
#[cfg(feature = "cuda")]
pub(super) fn nested_verify_tcmqa(device_prefix: bool, rows: usize, bound: usize) -> Result<bool> {
    if !device_prefix {
        return Ok(false);
    }
    ensure!(
        rows > 0 && rows <= bound,
        "nested device-prefix attention rows={rows} exceeds bound={bound}"
    );
    Ok(true)
}
impl Runtime {
    pub(super) fn native_workspace_slots(
        spec: &crate::model_spec::ModelSpec,
        rows: usize,
        waves: u32,
    ) -> Result<usize> {
        use crate::experts::catalogue::{ExpertGeometry, ExpertLayout};
        let geometry = ExpertGeometry::from_model(spec)?;
        let layout = ExpertLayout::new(
            spec.expert_format.context("native expert format missing")?,
            &geometry,
        )?;
        let rows = u64::try_from(rows)?;
        let live = (rows * u64::from(geometry.top_k)).min(u64::from(geometry.experts));
        usize::try_from(u64::from(waves) * live * layout.slot_bytes())
            .context("native GLM slot reservation exceeds usize")
    }

    pub(super) fn native_workspace(
        spec: &crate::model_spec::ModelSpec,
        manifest: &crate::format::checkpoint::TensorManifest,
        rows: usize,
        waves: u32,
    ) -> Result<usize> {
        use crate::experts::catalogue::{ExpertGeometry, ExpertLayout};
        let geometry = ExpertGeometry::from_model(spec)?;
        let layout = ExpertLayout::new(
            spec.expert_format.context("native expert format missing")?,
            &geometry,
        )?;
        let (h, i, e, k, layers) = (
            geometry.hidden as u64,
            geometry.intermediate as u64,
            geometry.experts as u64,
            geometry.top_k as u64,
            geometry.layers as u64,
        );
        let rows = u64::try_from(rows)?;
        let live = (rows * k).min(e);
        let slots = u64::from(waves) * live * layout.slot_bytes();
        let quant = |width: u64| width + width.div_ceil(128) * 4;
        let row_buffers = e * 4
            + k * 16
            + quant(h)
            + k * (i * 6 + quant(i) + h * 4)
            + i * 6
            + h * 2
            + 2 * quant(h)
            + quant(i)
            + 4;
        // The route GEMMs run on the handles the load made before its reading. A step keeps the ids and
        // the weights of its route: 64 B at top-8.
        let route_plan = 64u64;
        let route_padding: u64 = (1..=rows)
            .map(|r| ((r * k).next_multiple_of(4) - r * k) * 4)
            .sum();
        let plans =
            layers * (rows * route_plan + rows * (rows + 1) / 2 * row_buffers + route_padding);
        let tables = layers * (e * 6 * 8 + e * 4 + rows * e * 4);
        let native_inputs = manifest
            .entries
            .values()
            .filter(|entry| {
                entry.load
                    && entry.is_linear_projection()
                    && !entry.is_routed_expert()
                    && entry.dtype == safetensors::Dtype::F8_E4M3
            })
            .try_fold(0u64, |sum, entry| {
                let &width = entry
                    .shape
                    .get(1)
                    .context("native projection is not a matrix")?;
                sum.checked_add(quant(width as u64))
                    .context("native projection scratch overflow")
            })?
            * rows;
        let mult = u64::from(
            spec.glm5_next
                .as_ref()
                .context("GLM configuration missing")?
                .hc_mult,
        );
        let hc = rows * (4 * mult * h + (4 * mult + mult * mult + mult * (mult + 2) + 1) * 4);
        let dsa = rows * ((512 * 2 + 1 + 2051) * 4 + 257 * 2);
        usize::try_from(slots + plans + tables + native_inputs + hc + dsa)
            .context("native workspace exceeds address space")
    }

    pub(super) fn select_positions(
        &self,
        stream: &Arc<CudaStream>,
        meta: crate::backend::gpu::contracts::SeqRef,
        workspace_rows: usize,
    ) -> Result<()> {
        if self.attention.is_none() {
            return Ok(());
        }
        let (table, _table) = self.positions.device_ptr(stream);
        let (active, _active) = self.active_positions.device_ptr(stream);
        let max_rows = u32::try_from(workspace_rows)?;
        unsafe {
            stream
                .launch_builder(&self.gather_positions)
                .arg(&table)
                .arg(&active)
                .arg(&meta.ptr)
                .arg(&max_rows)
                .launch(grid((workspace_rows * 3).div_ceil(256).min(65535), 256))?;
        }
        Ok(())
    }
    #[cfg(feature = "cuda")]
    pub(in crate::backend::gpu::engine) fn checkpoint_path(&self) -> &Path {
        &self.checkpoint_dir
    }
    #[cfg(test)]
    pub(in crate::backend::gpu::engine) fn position_values(
        &self,
        stream: &Arc<CudaStream>,
    ) -> Result<Vec<i32>> {
        let values = stream.clone_dtoh(&self.positions)?;
        Ok(values)
    }
    pub(super) fn check_media_reservation(
        &self,
        audio: bool,
        vision: bool,
        request: usize,
    ) -> Result<()> {
        if self.media_reserved_bytes == 0 {
            return Ok(());
        }
        let required = self
            .catalog
            .manifest
            .entries
            .values()
            .filter(|entry| match entry.scope {
                crate::format::checkpoint::TensorScope::Audio => audio || self.audio.is_some(),
                crate::format::checkpoint::TensorScope::Vision => vision || self.vision.is_some(),
                _ => false,
            })
            .try_fold(request, |sum, entry| {
                sum.checked_add(entry.bytes)
                    .context("media reservation extent overflow")
            })?;
        ensure!(
            required <= self.media_reserved_bytes,
            "media request exceeds setup reservation: required={required} reserved={}",
            self.media_reserved_bytes
        );
        Ok(())
    }

    pub(in crate::backend::gpu::engine) fn vision_bytes(&self) -> usize {
        self.vision_bytes
    }
    pub(super) fn row_bytes(spec: &crate::model_spec::ModelSpec) -> Result<usize> {
        crate::plan::work_layout::RowWorkSpec::new(spec)?
            .row_bytes()?
            .checked_add(spec.q_heads as usize * size_of::<f32>())
            .and_then(|n| n.checked_add(3 * size_of::<i32>()))
            .and_then(|n| {
                if spec.architecture == crate::model_spec::Architecture::Flint {
                    n.checked_add(2 * 4 * 128 * size_of::<bf16>())
                } else {
                    Some(n)
                }
            })
            .context("Q38 row workspace including FA2 LSE overflow")
    }
    pub(super) fn fixed_bytes(
        spec: &crate::model_spec::ModelSpec,
        capacity: usize,
    ) -> Result<usize> {
        capacity
            .checked_mul(3 * size_of::<i32>())
            .and_then(|n| n.checked_add(spec.vocab as usize * 2 + 12 + 64 * size_of::<u64>()))
            .and_then(|n| {
                if spec.architecture == crate::model_spec::Architecture::Flint {
                    n.checked_add(spec.vocab as usize * 4)
                        .and_then(|n| n.checked_add(2 * 4 * 512 * 128 * size_of::<bf16>()))
                } else {
                    Some(n)
                }
            })
            .context("Q38 fixed workspace overflow")
    }
    pub(super) fn mtp_decode_split(model: &crate::model_spec::ModelSpec) -> bool {
        cfg!(feature = "cuda") && model.moe.is_none() && model.mtp_layers > 0
    }

    pub(super) fn verify_workspace(
        attention: &FullAttentionSpec,
        rows: usize,
        capacity: usize,
        decode_split: bool,
    ) -> Result<crate::plan::op_contract::WorkspaceReq> {
        if cfg!(feature = "rocm") || decode_split {
            FullAttentionOps::decode_workspace(
                attention,
                u32::try_from(rows)?,
                u32::try_from(capacity)?,
            )
        } else {
            FullAttentionOps::workspace(attention, limits(rows, capacity)?)
        }
    }

    pub(in crate::backend::gpu::engine) fn workspace(
        model: &crate::model_spec::ModelSpec,
        rows: usize,
        capacity: usize,
        policy: GdnPolicy,
        (verify_rows, draft): (usize, bool),
        stream: Option<&Arc<CudaStream>>,
    ) -> Result<usize> {
        if model.architecture == crate::model_spec::Architecture::Flint {
            let moe = model.moe.context("Flint MoE geometry missing")?;
            let (hidden, intermediate, experts, top_k) = (
                model.hidden as usize,
                moe.expert_intermediate as usize,
                moe.experts as usize,
                moe.experts_per_tok as usize,
            );
            let decode = crate::backend::gpu::ops::moe::decode::decode_scratch_bytes_mixed(
                rows,
                top_k,
                intermediate,
                moe.shared_intermediate as usize,
            );
            let prefill =
                crate::backend::gpu::ops::moe::prefill::prefill_scratch_bytes_mixed_with_boundary(
                    rows,
                    rows,
                    top_k,
                    experts,
                    hidden,
                    (intermediate, moe.shared_intermediate as usize),
                    (None, model.routed_weight_boundary()),
                )?;
            return Ok(usize::try_from(decode.max(prefill).div_ceil(256) * 256)?);
        }
        if matches!(
            model.architecture,
            crate::model_spec::Architecture::Gemma4
                | crate::model_spec::Architecture::EmbeddingGemma2
        ) {
            let stream = stream.context("Gemma workspace admission requires a device stream")?;
            let layers = model.layers.len();
            let per_layer_input = model.per_layer_input.unwrap_or(0) as usize;
            let per_layer_inputs = rows
                .checked_mul(layers)
                .and_then(|n| n.checked_mul(per_layer_input))
                .and_then(|n| n.checked_mul(2))
                .context("PLE admission bytes overflow")?;
            let rope_tables = capacity
                .checked_mul(256 + 512)
                .and_then(|n| n.checked_mul(2))
                .context("RoPE admission bytes overflow")?;
            let flash = model.layers.iter().try_fold(0usize, |total, layer| {
                let geometry = layer.geometry.context("Gemma attention geometry missing")?;
                Flash::workspace(
                    stream,
                    rows,
                    model.q_heads as usize,
                    geometry.head_dim as usize,
                    capacity,
                )?
                .checked_add(total)
                .context("Flash admission bytes overflow")
            })?;
            let staging = attention_kv_stage_elements(model, rows, capacity)?
                .checked_mul(4)
                .context("KV staging admission bytes overflow")?;
            let decode = RingDecode::workspace(
                model.q_heads as usize,
                model
                    .layers
                    .iter()
                    .filter_map(|l| l.sliding_window)
                    .max()
                    .context("sliding window missing")? as usize,
            )?
            .max(CausalDecodeD512::workspace(
                model.q_heads as usize,
                capacity,
            )?);
            #[cfg(test)]
            let diagnostics = {
                let intermediate = model
                    .layers
                    .iter()
                    .filter_map(|layer| layer.geometry.map(|g| g.intermediate as usize))
                    .max()
                    .context("Gemma diagnostic intermediate missing")?;
                let vocabulary =
                    if model.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
                        0
                    } else {
                        model.vocab as usize
                    };
                rows.checked_mul(vocabulary + 2 * intermediate)
                    .and_then(|n| n.checked_mul(size_of::<bf16>()))
                    .context("Gemma diagnostic bytes overflow")?
            };
            #[cfg(not(test))]
            let diagnostics = 0;
            return per_layer_inputs
                .checked_add(diagnostics)
                .and_then(|n| n.checked_add(rope_tables))
                .and_then(|n| n.checked_add(flash))
                .and_then(|n| n.checked_add(staging))
                .and_then(|n| n.checked_add(decode))
                .context("Gemma admission bytes overflow");
        }
        let attention = if model.architecture == crate::model_spec::Architecture::Glm5Next {
            None
        } else {
            Some(FullAttentionSpec::from_model(model)?)
        };
        let gdn = GdnSpec::from_model(model)?;
        let (attention_prefill, attention_decode, attention_nested_verify) =
            if let Some(attention) = attention.as_ref() {
                (
                    if cfg!(feature = "rocm") {
                        FullAttentionOps::workspace(attention, limits(rows, capacity)?)?
                    } else {
                        FullAttentionOps::preprocess_workspace(attention, limits(rows, capacity)?)?
                    },
                    FullAttentionOps::decode_workspace(attention, 1, u32::try_from(capacity)?)?,
                    Self::verify_workspace(
                        attention,
                        rows.min(verify_rows),
                        capacity,
                        draft || Self::mtp_decode_split(model),
                    )?,
                )
            } else {
                (
                    crate::plan::op_contract::WorkspaceReq {
                        bytes: 0,
                        alignment: 256,
                    },
                    crate::plan::op_contract::WorkspaceReq {
                        bytes: 0,
                        alignment: 256,
                    },
                    crate::plan::op_contract::WorkspaceReq {
                        bytes: 0,
                        alignment: 256,
                    },
                )
            };
        let spec = gdn;
        let prefill = GdnOps::workspace(&spec, u32::try_from(rows)?, policy)?;
        let decode = GdnOps::workspace(&spec, 1, GdnPolicy::P2)?;
        ensure!(
            [
                attention_prefill.alignment,
                attention_decode.alignment,
                attention_nested_verify.alignment,
                prefill.alignment,
                decode.alignment,
            ]
            .iter()
            .all(|&a| a == 256),
            "operator scratch alignment differs from Engine arena"
        );
        Ok(usize::try_from(
            attention_prefill
                .bytes
                .max(attention_decode.bytes)
                .max(attention_nested_verify.bytes)
                .max(prefill.bytes)
                .max(decode.bytes),
        )?)
    }
    pub(in crate::backend::gpu::engine) fn new(
        engine: &Engine,
        checkpoint_dir: &Path,
        catalog: WeightCatalog,
        arena: Option<CudaSlice<u8>>,
        scratch_buffer: CudaSlice<u8>,
        kv_scratch: Option<(CudaSlice<bf16>, CudaSlice<bf16>)>,
        (verification, layer_exit): ((usize, bool), Option<usize>),
    ) -> Result<Self> {
        let (verify_rows, invariant) = verification;
        let s = &engine.device.stream;
        let rows = engine.workspace_rows;
        let flint = engine.model_spec.architecture == crate::model_spec::Architecture::Flint;
        let gemma = matches!(
            engine.model_spec.architecture,
            crate::model_spec::Architecture::Gemma4
                | crate::model_spec::Architecture::EmbeddingGemma2
        );
        let attention = if flint
            || gemma
            || engine.model_spec.architecture == crate::model_spec::Architecture::Glm5Next
        {
            None
        } else {
            Some(FullAttentionSpec::from_model(&engine.model_spec)?)
        };
        let decode_limits = attention
            .as_ref()
            .map(|spec| -> Result<AttentionLimits> {
                let mut bound = limits(1, engine.capacity)?;
                bound.key_chunk = FullAttentionOps::decode_key_chunk(
                    &engine.device.ctx,
                    spec,
                    bound.capacity,
                    engine
                        .state
                        .kv
                        .first()
                        .is_some_and(|kv| kv.compact.is_some()),
                )?;
                Ok(bound)
            })
            .transpose()?;
        let gdn = if flint || gemma {
            None
        } else {
            Some(GdnSpec::from_model(&engine.model_spec)?)
        };
        let gdn_policy = if flint {
            GdnPolicy::P2
        } else {
            GdnPolicy::for_model(&engine.device.info, engine.model_spec.architecture)
        };
        let common = CommonOpsRef::new_with_swiglu_rounding(
            &engine.device.ctx,
            engine.model_spec.swiglu_rounding(),
            engine.model_spec.swiglu_limit(),
        )?;
        let positions = s.clone_htod(
            &crate::media::vision_input::PositionPlan::text(1, engine.capacity)?.packed_axes()?,
        )?;
        let active_positions = s.alloc_zeros(rows * 3)?;
        let mask = s.clone_htod(
            &(0..64)
                .map(|i| {
                    if i == 63 {
                        u64::MAX
                    } else {
                        (1u64 << (i + 1)) - 1
                    }
                })
                .collect::<Vec<_>>(),
        )?;
        let mut layers = Vec::new();
        let w = &engine.work;
        let mw = if gemma {
            None
        } else {
            Some(w.mixer.as_ref().context("Q38 mixer work missing")?)
        };
        let rope_module = if flint || gemma {
            Some(cubin::module(&engine.device.ctx, "rope")?)
        } else {
            None
        };
        let flint_rope_fault = if flint {
            let module = rope_module.as_ref().context("Flint rope module missing")?;
            Some(crate::backend::gpu::ops::common::fp16_fault(
                &engine.device.ctx,
                module,
                "Flint QK-norm RoPE",
            )?)
        } else {
            None
        };
        let gemma_ops = if gemma {
            let depth = engine.model_spec.layers.len();
            let mut tables = Vec::new();
            for full in [false, true] {
                let geometry = engine
                    .model_spec
                    .layers
                    .iter()
                    .find_map(|layer| layer.geometry.filter(|g| (g.head_dim == 512) == full))
                    .context("per-layer RoPE geometry missing")?;
                tables
                    .push(s.clone_htod(&geometry.rope.table(geometry.head_dim, engine.capacity)?)?);
            }
            let rope_tables: [CudaSlice<bf16>; 2] = tables
                .try_into()
                .map_err(|_| anyhow::anyhow!("two per-layer RoPE tables required"))?;
            let act = cubin::module(&engine.device.ctx, "act")?;
            let embed = cubin::module(&engine.device.ctx, "embed")?;
            let sample = cubin::module(&engine.device.ctx, "sample")?;
            #[cfg(test)]
            let mlp_elements = rows
                * engine
                    .model_spec
                    .layers
                    .iter()
                    .filter_map(|layer| {
                        layer
                            .geometry
                            .map(|geometry| geometry.intermediate as usize)
                    })
                    .max()
                    .context("Gemma MLP diagnostic geometry missing")?;
            Some(GemmaOps {
                scaled_embed: embed.load_function("embed_scale_broadcast")?,
                softcap: act.load_function("softcap")?,
                softcap_argmax: sample.load_function("softcap_argmax")?,
                gated_activation: crate::backend::gpu::ops::common::SiluMul::new(
                    &engine.device.ctx,
                    &act,
                )?,
                rope: rope_module
                    .as_ref()
                    .context("table RoPE module missing")?
                    .load_function("qknorm_rope_table_kv")?,
                ring_decode: RingDecode::new(
                    &engine.device.ctx,
                    engine.model_spec.q_heads,
                    engine.model_spec.kv_heads,
                    engine
                        .model_spec
                        .layers
                        .iter()
                        .filter_map(|l| l.sliding_window)
                        .max()
                        .context("sliding window missing")?,
                    1.0,
                )?,
                causal_decode_d512: CausalDecodeD512::new(
                    &engine.device.ctx,
                    engine.model_spec.q_heads,
                    engine
                        .model_spec
                        .layers
                        .iter()
                        .find(|l| l.sliding_window.is_none())
                        .and_then(|l| l.geometry)
                        .context("Gemma 4 full-attention layer geometry missing")?
                        .kv_heads
                        .unwrap_or(engine.model_spec.kv_heads),
                    engine.capacity as u32,
                    1.0,
                )?,
                shared_rope: rope_module
                    .as_ref()
                    .context("table RoPE module missing")?
                    .load_function("qknorm_rope_table_shared_kv")?,
                branch_add: cubin::module(&engine.device.ctx, "q38_common")?
                    .load_function("rms_branch_add")?,
                branch_add_vec: cubin::module(&engine.device.ctx, "q38_common")?
                    .load_function("rms_branch_add_vec")?,
                branch_add_vec_decode: matches!(
                    engine.model_spec.hidden as usize,
                    768 | 1536 | 2560 | 3840 | 5376
                ),
                rope_tables,
                embedding_projection: if engine.model_spec.architecture
                    == crate::model_spec::Architecture::EmbeddingGemma2
                {
                    Some((
                        matrix(
                            catalog.bf16("language_model.embedding_projection.weight")?,
                            s,
                            0,
                            768,
                            engine.model_spec.hidden as usize,
                        )?,
                        embed.load_function("mean_pool_l2")?,
                    ))
                } else {
                    None
                },
                embedding_normalize: if engine.model_spec.architecture
                    == crate::model_spec::Architecture::EmbeddingGemma2
                {
                    Some(embed.load_function("l2_normalize")?)
                } else {
                    None
                },
                ple: engine
                    .model_spec
                    .per_layer_input
                    .map(|width| -> Result<_> {
                        let width = width as usize;
                        let embedding = engine.model_spec.architecture
                            == crate::model_spec::Architecture::EmbeddingGemma2;
                        let hidden = engine.model_spec.hidden as usize;
                        let gate_decode_fused = !embedding
                            && width > 0
                            && width.is_multiple_of(8)
                            && hidden > 0
                            && hidden.is_multiple_of(8);
                        let gate_rows_per_block = if gate_decode_fused {
                            let sms = engine.device.info.sms.max(1);
                            u32::try_from(width.div_ceil(sms).max(1))
                                .context("PLE gate rows_per_block overflow")?
                        } else {
                            1
                        };
                        Ok(PerLayerInputs {
                            combine: if embedding {
                                embed.load_function("per_layer_projection")?
                            } else {
                                embed.load_function("per_layer_input")?
                            },
                            table: if embedding {
                                None
                            } else {
                                Some(matrix(
                                    catalog.bf16(
                                        "model.language_model.embed_tokens_per_layer.weight",
                                    )?,
                                    s,
                                    0,
                                    engine.model_spec.vocab as usize,
                                    depth * width,
                                )?)
                            },
                            projection: matrix(
                                catalog.bf16(if embedding {
                                    "language_model.ple.per_layer_model_projection.weight"
                                } else {
                                    "model.language_model.per_layer_model_projection.weight"
                                })?,
                                s,
                                0,
                                depth * width,
                                engine.model_spec.hidden as usize,
                            )?,
                            norm: vector(
                                catalog.bf16(if embedding {
                                    "language_model.ple.per_layer_projection_norm.weight"
                                } else {
                                    "model.language_model.per_layer_projection_norm.weight"
                                })?,
                                s,
                            )?,
                            inputs: s.alloc_zeros(rows * depth * width)?,
                            gate_rows_per_block,
                            gate_decode_fused,
                        })
                    })
                    .transpose()?,
                #[cfg(test)]
                logits: s.alloc_zeros(
                    if engine.model_spec.architecture
                        == crate::model_spec::Architecture::EmbeddingGemma2
                    {
                        0
                    } else {
                        rows * engine.model_spec.vocab as usize
                    },
                )?,
                #[cfg(test)]
                mlp_activation: s.alloc_zeros(mlp_elements)?,
            })
        } else {
            None
        };
        #[cfg(feature = "cuda")]
        let mut row_family_bound: std::collections::BTreeSet<(
            String,
            usize,
            usize,
            String,
            usize,
            usize,
        )> = std::collections::BTreeSet::new();
        #[cfg(feature = "cuda")]
        let mut row_family_skinny: std::collections::BTreeSet<(
            String,
            usize,
            usize,
            usize,
        )> = std::collections::BTreeSet::new();
        let active_layers = layer_exit.map_or(engine.model_spec.layers.len(), |last| last + 1);
        for (i, layout) in engine
            .model_spec
            .layers
            .iter()
            .enumerate()
            .take(active_layers)
        {
            let plan =
                LayerDequantPlan::from_model(&catalog.manifest, i as u32, &engine.model_spec)?;
            let prefix = plan.prefix.clone();
            let weight = |name: &str| vector(catalog.bf16(&format!("{prefix}{name}"))?, s);
            let arena_view = arena.as_ref().map(|b| scratch(b, s));
            let mut linear = LayerLinearPlan::bind(&plan, &catalog, arena_view.as_ref(), s)?;
            if gemma {
                let geometry = layout.geometry.context("Gemma 4 layer geometry missing")?;
                let shared_projection =
                    geometry.head_dim == 512 && engine.model_spec.per_layer_input.is_none();
                linear.fuse_pair(
                    &plan,
                    &catalog.manifest,
                    glm5_next::GLM_MLP_GATE_PROJ,
                    glm5_next::GLM_MLP_UP_PROJ,
                    glm5_next::GLM_MLP_GATE_UP_PROJ,
                )?;
                if !geometry.kv_reader && !shared_projection {
                    linear.fuse_pair(
                        &plan,
                        &catalog.manifest,
                        glm5_next::GLM_ATTN_Q_PROJ,
                        glm5_next::GLM_ATTN_V_PROJ,
                        glm5_next::GLM_ATTN_QV_PROJ,
                    )?;
                }
            }
            let ffn = BoundFfn::bind(&engine.model_spec, &mut linear)?;
            if engine.model_spec.architecture == crate::model_spec::Architecture::Glm5Next {
                linear.prepare_native(engine.blas.fp8_ops()?, s, rows as u32)?;
                #[cfg(feature = "cuda")]
                if verify_rows > 1 {
                    let binding = linear
                        .bind_row_families(&engine.blas, u32::try_from(verify_rows)?)
                        .with_context(|| {
                            format!(
                                "GLM row-invariant paths on {} ({} SMs)",
                                engine.device.info.name, engine.device.info.sms
                            )
                        })?;
                    row_family_bound.extend(binding.family.iter().map(|(role, shape, chosen)| {
                        (
                            role.clone(),
                            shape.output,
                            shape.input,
                            format!("{:?}", chosen.id),
                            chosen.ctas_one_row.unwrap_or(0),
                            chosen.ctas_verify_rows.unwrap_or(0),
                        )
                    }));
                    row_family_skinny.extend(binding.skinny.iter().map(|(role, shape, grid)| {
                        (
                            role.clone(),
                            shape.output,
                            shape.input,
                            grid.0 as usize * grid.1 as usize * grid.2 as usize,
                        )
                    }));
                }
            }
            let native = NativeFfn::new(
                engine,
                &catalog,
                i,
                &ffn,
                rows,
                engine.native_route.as_ref(),
            )?;
            let mixer = match layout.mixer {
                Mixer::FullAttention => {
                    if engine.model_spec.architecture == crate::model_spec::Architecture::Glm5Next {
                        Self::new_dsa_mixer(engine, rows, &prefix, &catalog, s)?
                    } else if flint {
                        Self::new_flint_mixer(
                            &rope_module,
                            flint_rope_fault.as_ref(),
                            &catalog,
                            &prefix,
                            s,
                            &weight,
                        )?
                    } else if gemma {
                        Self::new_gemma_mixer(engine, layout, rows, s, &weight)?
                    } else {
                        Self::new_attention_mixer(
                            engine,
                            layout,
                            &attention,
                            &weight,
                            &kv_scratch,
                            &scratch_buffer,
                            (
                                mw,
                                &mask,
                                &common,
                                decode_limits,
                                &active_positions,
                                (verify_rows, invariant),
                            ),
                        )?
                    }
                }
                Mixer::Gdn => {
                    let spec = gdn.context("GDN layer has no GDN specification")?;
                    let native_kda = matches!(
                        spec.gate_mode,
                        crate::plan::op_contract::GdnGateMode::PerChannel { .. }
                    );
                    let mixer_prefix = if native_kda {
                        "self_attn."
                    } else {
                        "linear_attn."
                    };
                    let mw = mw.context("Q38 mixer work missing")?;
                    let cd = spec.conv_dim()?;
                    let a_width = spec.ab_width()? as usize - spec.hv as usize;
                    let state = &engine.state.gdn[layout.state_index as usize];
                    let bind = |active_rows| {
                        GdnOps::prepare_policy(
                            &engine.device.ctx,
                            &spec,
                            active_rows as u32,
                            GdnBindings {
                                qkv: matrix(&w.qkv, s, 0, active_rows, cd as usize)?,
                                a: if matches!(
                                    spec.gate_mode,
                                    crate::plan::op_contract::GdnGateMode::PerChannel { .. }
                                ) {
                                    Self::gdn_gate_per_channel(mw, s, active_rows, &spec)?
                                } else {
                                    Self::gdn_gate_per_head(mw, s, active_rows, &spec)?
                                },
                                b: matrix(
                                    &mw.ab,
                                    s,
                                    rows * a_width,
                                    active_rows,
                                    spec.hv as usize,
                                )?,
                                conv_weight: GdnConvWeights::bind(
                                    &catalog,
                                    s,
                                    &format!("{prefix}{mixer_prefix}"),
                                    spec,
                                )?,
                                decay: GdnDecayWeights::bind(
                                    &catalog,
                                    s,
                                    &format!("{prefix}{mixer_prefix}"),
                                    spec,
                                )?,
                                core_out: TensorMut(heads(
                                    &w.attn,
                                    s,
                                    0,
                                    active_rows,
                                    spec.hv,
                                    spec.dv,
                                )?),
                                s: TensorMut(view(
                                    &state.s,
                                    s,
                                    0,
                                    [spec.hv, spec.dk, spec.dv],
                                    [
                                        u64::from(spec.dk) * u64::from(spec.dv),
                                        u64::from(spec.dv),
                                        1,
                                    ],
                                )?),
                                history: TensorMut(view(
                                    &state.history,
                                    s,
                                    0,
                                    [cd, spec.history_width],
                                    [u64::from(spec.history_width), 1],
                                )?),
                            },
                            gdn_policy,
                        )
                    };
                    let decode_plan = bind(1)?;
                    #[cfg(feature = "cuda")]
                    let decode_plan = {
                        let mut plan = decode_plan;
                        plan.enable_decode_fusions(s)?;
                        plan
                    };
                    BoundMixer::Gdn {
                        norm: weight(if native_kda {
                            glm5_next::GLM_ATTN_O_NORM
                        } else {
                            "linear_attn.norm.weight"
                        })?,
                        prefill: PrefillPlans::bind(
                            bind(rows)?,
                            (rows, verify_rows),
                            |plan, rows| plan.for_rows(rows, None),
                        )?,
                        verify: Vec::new(),
                        replay: Vec::new(),
                        decode: Box::new(decode_plan),
                    }
                }
            };
            let produces_next_norm = gemma
                || matches!(
                    &*crate::generate::model::layer_program(&engine.model_spec, i)?,
                    [
                        ..,
                        crate::generate::model::LayerStage::PerLayerInput,
                        crate::generate::model::LayerStage::Common(
                            crate::backend::Operator::NextNorm
                        )
                    ]
                );
            ensure!(
                !produces_next_norm
                    || (gemma_ops.is_some()
                        && matches!(norm_mode(&engine.model_spec), RmsMode::Unrounded)),
                "layer-end norm producer requires the bound unrounded branch operation"
            );
            layers.push(Layer {
                #[cfg(feature = "cuda")]
                mixer_format: engine.model_spec.linear_format.for_mixer(layout.mixer),
                linear,
                ffn,
                native,
                input_norm: weight(glm5_next::GLM_INPUT_LAYERNORM)?,
                post_norm: weight(glm5_next::GLM_POST_ATTENTION_LAYERNORM)?,
                pre_ffn_norm: gemma
                    .then(|| weight("pre_feedforward_layernorm.weight"))
                    .transpose()?,
                post_ffn_norm: gemma
                    .then(|| weight("post_feedforward_layernorm.weight"))
                    .transpose()?,
                post_ple_norm: (gemma && engine.model_spec.per_layer_input.is_some())
                    .then(|| {
                        weight(
                            if engine.model_spec.architecture
                                == crate::model_spec::Architecture::EmbeddingGemma2
                            {
                                "ple_block.post_per_layer_input_norm.weight"
                            } else {
                                "post_per_layer_input_norm.weight"
                            },
                        )
                    })
                    .transpose()?,
                layer_scalar: gemma.then(|| weight("layer_scalar")).transpose()?,
                produces_next_norm,
                mixer,
            });
        }
        #[cfg(feature = "cuda")]
        if verify_rows > 1
            && engine.model_spec.architecture == crate::model_spec::Architecture::Glm5Next
        {
            eprintln!(
                "{}",
                serde_json::json!({"glm_row_family": {
                    "verify_rows": verify_rows,
                    "bound": row_family_bound.iter().map(|(role, output, input, algorithm, ctas_one_row, ctas_verify_rows)| serde_json::json!({"role": role, "output": output, "input": input, "algorithm": algorithm, "ctas_one_row": ctas_one_row, "ctas_verify_rows": ctas_verify_rows})).collect::<Vec<_>>(),
                    "skinny": row_family_skinny.iter().map(|(role, output, input, ctas_one_row)| serde_json::json!({"role": role, "output": output, "input": input, "ctas_one_row": ctas_one_row})).collect::<Vec<_>>()
                }})
            );
        }
        let module = crate::backend::gpu::cubin::module(&engine.device.ctx, "q38_common")?;
        let head = catalog
            .tensors
            .contains_key("lm_head.weight")
            .then(|| catalog.linear_ref("lm_head.weight", s))
            .transpose()?;
        let nvfp4_buckets = if engine.model_spec.linear_format
            == crate::model_spec::LinearFormat::NvFp4
            && engine.model_spec.moe.is_none()
            && arena.is_some()
            && !invariant
        {
            Nvfp4Buckets::for_arch(&engine.device.info.arch)
        } else {
            Nvfp4Buckets::None
        };
        let runtime = Self {
            attention,
            gdn,
            gemma: gemma_ops,
            checkpoint_dir: checkpoint_dir
                .canonicalize()
                .context("resolve Q38 checkpoint directory")?,
            vision: None,
            vision_bytes: 0,
            media_reserved_bytes: 0,
            audio: None,
            image_blocks: None,
            #[cfg(test)]
            audio_encode_calls: 0,
            #[cfg(test)]
            vision_encode_calls: 0,
            #[cfg(test)]
            glm_calls: (engine.model_spec.architecture
                == crate::model_spec::Architecture::Glm5Next)
                .then(|| std::cell::RefCell::new(vec![[0; 10]; engine.model_spec.layers.len()])),
            positions,
            active_positions,
            gather_positions: crate::backend::gpu::cubin::module(
                &engine.device.ctx,
                "q38_vision_io",
            )?
            .load_function("q38_text_positions")?,
            catalog,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            dense_graphs: Vec::new(),
            nvfp4_buckets,
            split_nvfp4: nvfp4_buckets == Nvfp4Buckets::Full,
            arena,
            scratch: scratch_buffer,
            kv_scratch,
            prompt: None,
            #[cfg(feature = "cuda")]
            haru: None,
            mask,
            layers,
            head,
            common,
            #[cfg(feature = "cuda")]
            joint: checkpoint_dir
                .join("joint_head.safetensors")
                .is_file()
                .then(|| {
                    crate::backend::gpu::engine::models::clef_flash::joint_schema::load_joint_weights(
                        checkpoint_dir,
                        &engine.device.stream,
                    )
                })
                .transpose()?,
            advance: module.load_function("q38_advance")?,
            prepared: BTreeSet::new(),
            workspace_rows: u32::try_from(rows)?,
            #[cfg(feature = "cuda")]
            verify_rows,
            layer_exit,
            #[cfg(feature = "cuda")]
            embed_source: None,
        };
        #[cfg(feature = "rocm")]
        runtime.bind_linear_calls(engine, invariant)?;
        Ok(runtime)
    }
    /// cfg(test) control readback: nonzero element count and absmax of the
    /// first catalog tensor of `layer` whose name contains `needle`.
    #[cfg(all(test, feature = "cuda"))]
    pub(in crate::backend::gpu::engine) fn plant_readback(
        &self,
        stream: &std::sync::Arc<crate::backend::gpu::CudaStream>,
        layer: usize,
        needle: &str,
    ) -> Result<(usize, f32)> {
        let name = self
            .catalog
            .tensors
            .keys()
            .find(|k| k.contains(&format!("layers.{layer}.")) && k.contains(needle))
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("{needle} for layer {layer} not found"))?;
        let host = stream.clone_dtoh(self.catalog.bf16(&name)?)?;
        let nonzero = host.iter().filter(|v| v.to_bits() != 0).count();
        let absmax = host.iter().fold(0.0f32, |m, v| m.max(v.to_f32().abs()));
        Ok((nonzero, absmax))
    }

    #[cfg(feature = "rocm")]
    fn bind_linear_calls(&self, engine: &Engine, invariant: bool) -> Result<()> {
        if engine.model_spec.architecture == crate::model_spec::Architecture::Glm5Next
            || engine.model_spec.linear_format.fp8_layout().is_none()
        {
            return Ok(());
        }
        let ops = engine.blas.fp8_ops()?;
        let stream = &engine.device.stream;
        let work = &engine.work;
        let mixer = work.mixer.as_ref().context("HIP mixer workspace missing")?;
        let hidden = engine.model_spec.hidden as usize;
        let q_width = engine.model_spec.q_width as usize;
        let kv_width = (engine.model_spec.kv_heads * engine.model_spec.head_dim) as usize;
        let extent = engine.workspace_rows;
        let buckets = (1..=self.workspace_rows)
            .map(|rows| bucketed_prefill_rows(rows, self.workspace_rows))
            .collect::<Result<BTreeSet<_>>>()?;
        for rows in buckets {
            let rows = rows as usize;
            let invariant = invariant && rows <= crate::plan::linear::MAX_SKINNY_ROWS;
            for layer in &self.layers {
                let input = matrix(&work.n, stream, 0, rows, hidden)?;
                let (role, width) = match &layer.mixer {
                    BoundMixer::Dsa { .. } => Self::bind_dsa_linear()?,
                    BoundMixer::Flint { .. } => Self::bind_flint_linear()?,
                    BoundMixer::Gemma { .. } => Self::bind_gemma_linear()?,
                    BoundMixer::Attention { .. } => Self::bind_attention_linear(
                        layer,
                        ops,
                        input,
                        work,
                        stream,
                        (rows, q_width, kv_width, extent),
                        invariant,
                    )?,
                    BoundMixer::Gdn { .. } => self.bind_gdn_linear(
                        layer,
                        ops,
                        input,
                        work,
                        (mixer, stream, rows, extent, invariant),
                    )?,
                };
                layer.linear.bind_call(
                    ops,
                    role,
                    matrix(&work.attn, stream, 0, rows, width)?,
                    &TensorMut(matrix(&work.out, stream, 0, rows, hidden)?),
                    invariant,
                )?;
                if matches!(layer.ffn, BoundFfn::Dense) {
                    let intermediate = engine.model_spec.intermediate as usize;
                    for (role, offset) in [
                        (glm5_next::GLM_MLP_GATE_PROJ, 0),
                        (glm5_next::GLM_MLP_UP_PROJ, extent * intermediate),
                    ] {
                        layer.linear.bind_call(
                            ops,
                            role,
                            input,
                            &TensorMut(matrix(&work.gu, stream, offset, rows, intermediate)?),
                            invariant,
                        )?;
                    }
                    layer.linear.bind_call(
                        ops,
                        glm5_next::GLM_MLP_DOWN_PROJ,
                        matrix(&work.act, stream, 0, rows, intermediate)?,
                        &TensorMut(matrix(&work.out, stream, 0, rows, hidden)?),
                        invariant,
                    )?;
                }
            }
        }
        Ok(())
    }
    pub(super) fn prepare(
        &mut self,
        blas: &Blas,
        rows: u32,
        spec: &crate::model_spec::ModelSpec,
    ) -> Result<()> {
        self.prepare_dimensions(blas, rows, spec.vocab, spec.hidden)
    }
    fn prepare_dimensions(
        &mut self,
        blas: &Blas,
        rows: u32,
        vocab: u32,
        hidden: u32,
    ) -> Result<()> {
        if self.prepared.contains(&rows) {
            return Ok(());
        }
        for layer in &mut self.layers {
            layer.linear.prepare(blas, rows)?;
            layer.ffn.prepare(blas, rows)?;
        }
        if let Some(ple) = self.gemma.as_ref().and_then(|ops| ops.ple.as_ref()) {
            blas.prepare_fixed(rows, ple.projection.shape[0], ple.projection.shape[1])?;
        }
        if let Some((weight, _)) = self
            .gemma
            .as_ref()
            .and_then(|ops| ops.embedding_projection.as_ref())
        {
            blas.prepare_fixed(rows, weight.shape[0], weight.shape[1])?;
        }
        if self.head.is_none()
            && self.layer_exit.is_none()
            && self
                .gemma
                .as_ref()
                .and_then(|ops| ops.embedding_projection.as_ref())
                .is_none()
        {
            blas.prepare_fixed(rows, vocab, hidden)?;
        }
        self.prepared.insert(rows);
        Ok(())
    }
    pub(in crate::backend::gpu::engine) fn prepare_prefill_rows(
        &mut self,
        blas: &Blas,
        rows: u32,
        vocab: u32,
        hidden: u32,
    ) -> Result<()> {
        let bound = prefill_bound(rows, self.workspace_rows, self.nvfp4_buckets)?;
        self.prepare_dimensions(blas, bound, vocab, hidden)
    }
    #[cfg(all(test, feature = "cuda"))]
    pub(in crate::backend::gpu::engine) fn gemma_logits(
        &self,
        stream: &Arc<CudaStream>,
        row: usize,
        vocab: usize,
    ) -> Result<Vec<bf16>> {
        let ops = self.gemma.as_ref().context("Gemma 4 operations missing")?;
        ensure!(
            row < ops.logits.len() / vocab,
            "Gemma 4 logit row outside binding"
        );
        stream
            .clone_dtoh(&ops.logits.slice(row * vocab..(row + 1) * vocab))
            .context("Gemma device readback failed")
    }

    pub(in crate::backend::gpu::engine) fn linear_rows(
        &self,
        rows: u32,
        phase: ExecutionPhase,
    ) -> Result<u32> {
        if phase == ExecutionPhase::Decode {
            return Ok(rows);
        }
        let bound = prefill_bound(rows, self.workspace_rows, self.nvfp4_buckets)?;
        ensure!(
            self.prepared.contains(&bound),
            "Q38 prefill Lt bucket {bound} was not bound before Ready"
        );
        Ok(bound)
    }

    pub(super) fn ensure_complete(&self) -> Result<()> {
        // These allocations own every address retained by the operator plans.
        ensure!(
            self.catalog.bytes > 0
                && self.arena.as_ref().is_none_or(|a| !a.is_empty())
                && self.mask.len() == 64,
            "Q38 owners missing"
        );
        Ok(())
    }

    #[cfg(all(feature = "cuda", test))]
    pub(crate) fn count_expert_unions_for_rows2(&self, stream: &Arc<CudaStream>) -> Result<usize> {
        let mut count = 0;
        for layer in &self.layers {
            if let Some(native) = &layer.native {
                let plan = native.plans.get(1).context("2-row native plan missing")?;
                let (ids, _) = plan.read_route(stream)?;
                let mut layer_set = std::collections::BTreeSet::<i32>::new();
                if ids.len() >= 16 {
                    layer_set.extend(&ids[..8]);
                    layer_set.extend(&ids[8..16]);
                }
                count += layer_set.len();
            }
        }
        Ok(count)
    }
}
