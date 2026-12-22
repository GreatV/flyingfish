use super::*;
mod bind;
mod run;

/// Cross-derived FFN geometry of one DeepSeek-V4.1 model, checked against
/// the config once at setup (stored layouts, model definition Gate/MoE).
#[derive(Debug)]
pub(super) struct FfnGeometry {
    pub(super) hidden: usize,
    pub(super) experts: usize,
    pub(super) top_k: usize,
    pub(super) expert_intermediate: usize,
    pub(super) shared_intermediate: usize,
    pub(super) limit: f32,
    pub(super) routed_scaling: f32,
    pub(super) score: RouterScore,
}

impl FfnGeometry {
    pub(super) fn new(spec: &ModelSpec) -> Result<Self> {
        let ds = spec
            .deepseek_v41
            .as_ref()
            .context("DeepSeek-V4.1 geometry missing")?;
        let moe = spec
            .moe
            .as_ref()
            .context("DeepSeek-V4.1 MoE geometry missing")?;
        ensure!(
            moe.score == RouterScore::SqrtSoftplus,
            "DeepSeek-V4.1 router score {:?} is not sqrt-softplus",
            moe.score
        );
        ensure!(
            !moe.shared_gate,
            "DeepSeek-V4.1 shared-expert sigmoid gate is not part of the model definition"
        );
        ensure!(
            (1..=1024).contains(&moe.experts),
            "DeepSeek-V4.1 routed expert count {} is outside [1, 1024]",
            moe.experts
        );
        ensure!(
            moe.experts_per_tok >= 1
                && moe.experts_per_tok <= 32
                && moe.experts_per_tok <= moe.experts,
            "DeepSeek-V4.1 top-k {} is outside [1, {}]",
            moe.experts_per_tok,
            moe.experts
        );
        for (name, dim) in [
            ("hidden", spec.hidden),
            ("expert intermediate", moe.expert_intermediate),
            ("shared intermediate", moe.shared_intermediate),
        ] {
            ensure!(
                dim >= 32 && dim.is_multiple_of(32),
                "DeepSeek-V4.1 FFN {name} {dim} is not a positive multiple of the 32-element scale block"
            );
        }
        ensure!(
            ds.swiglu_limit.is_finite() && ds.swiglu_limit > 0.0,
            "DeepSeek-V4.1 SwiGLU limit {} is not positive and finite",
            ds.swiglu_limit
        );
        ensure!(
            ds.routed_scaling_factor.is_finite() && ds.routed_scaling_factor > 0.0,
            "DeepSeek-V4.1 routed scaling {} is not positive and finite",
            ds.routed_scaling_factor
        );
        Ok(Self {
            hidden: spec.hidden as usize,
            experts: moe.experts as usize,
            top_k: moe.experts_per_tok as usize,
            expert_intermediate: moe.expert_intermediate as usize,
            shared_intermediate: moe.shared_intermediate as usize,
            limit: ds.swiglu_limit,
            routed_scaling: ds.routed_scaling_factor,
            score: moe.score,
        })
    }

    /// Byte extents of the layer FFN weight buffers (stored layouts).
    pub(super) fn ffn_weight_extents(&self) -> [(&'static str, usize); 10] {
        let blocks = |rows: usize, cols: usize| rows.div_ceil(32) * cols / 32;
        [
            ("gate_weight", 2 * self.experts * self.hidden),
            ("gate_bias", 4 * self.experts),
            ("norm", 2 * self.hidden),
            ("post_norm", 2 * self.hidden),
            ("shared_gate_codes", self.shared_intermediate * self.hidden),
            (
                "shared_gate_scales",
                blocks(self.shared_intermediate, self.hidden),
            ),
            ("shared_up_codes", self.shared_intermediate * self.hidden),
            (
                "shared_up_scales",
                blocks(self.shared_intermediate, self.hidden),
            ),
            ("shared_down_codes", self.hidden * self.shared_intermediate),
            (
                "shared_down_scales",
                blocks(self.hidden, self.shared_intermediate),
            ),
        ]
    }

    /// Byte extents of one routed expert's W4A8 weight buffers (stored
    /// layouts: E2M1 codes packed two per byte, one E8M0 scale per 32 elements
    /// of each row).
    pub(super) fn routed_weight_extents(&self) -> [(&'static str, usize); 6] {
        let inter = self.expert_intermediate;
        [
            ("gate_codes", inter * self.hidden / 2),
            ("gate_scales", inter * self.hidden / 32),
            ("up_codes", inter * self.hidden / 2),
            ("up_scales", inter * self.hidden / 32),
            ("down_codes", self.hidden * inter / 2),
            ("down_scales", self.hidden * inter / 32),
        ]
    }
}

/// Owned device weight bytes of one layer's shared FFN parts (the audited
/// manifest path uploads them byte-exact). Stored layouts: gate.weight
/// `[experts, hidden]` bf16, gate.bias `[experts]` f32 (the audited name; no
/// e_score_correction_bias in this checkpoint), norm/post_norm `[hidden]` bf16,
/// shared expert E4M3 codes `[intermediate, hidden]` / `[hidden, intermediate]`
/// with `[ceil(rows/32), cols/32]` E8M0 block scales.
pub struct FfnWeights {
    pub gate_weight: CudaSlice<u8>,
    pub gate_bias: CudaSlice<u8>,
    pub norm: CudaSlice<u8>,
    pub post_norm: CudaSlice<u8>,
    pub shared_gate_codes: CudaSlice<u8>,
    pub shared_gate_scales: CudaSlice<u8>,
    pub shared_up_codes: CudaSlice<u8>,
    pub shared_up_scales: CudaSlice<u8>,
    pub shared_down_codes: CudaSlice<u8>,
    pub shared_down_scales: CudaSlice<u8>,
}

/// One routed expert's W4A8 weight bytes: E2M1 codes packed two values per
/// byte with one E8M0 scale per 32 elements of each row.
pub struct RoutedExpertWeights {
    pub gate_codes: CudaSlice<u8>,
    pub gate_scales: CudaSlice<u8>,
    pub up_codes: CudaSlice<u8>,
    pub up_scales: CudaSlice<u8>,
    pub down_codes: CudaSlice<u8>,
    pub down_scales: CudaSlice<u8>,
}

/// Bound FFN state of one layer: the shared parts, the routed expert subset,
/// the host mirror of the router bias (the per-row device expansion is
/// rebuilt from it when the workspace grows) and the device dispatch table
/// of the bound routed experts (`[experts, 6]` weight addresses plus the
/// residency mask; built by `finish_routed`, invalidated by `bind_routed`).
pub(super) struct LayerFfn {
    pub(super) weights: FfnWeights,
    routed: Vec<Option<RoutedExpertWeights>>,
    gate_bias: Vec<f32>,
    bias_expanded: CudaSlice<f32>,
    pub(super) slots: Option<CudaSlice<u64>>,
    slot_valid: CudaSlice<u32>,
}

impl FfnWeights {
    fn shared_views(
        &self,
        s: &Arc<CudaStream>,
        g: &FfnGeometry,
    ) -> Result<w8a8::W8A8SharedWeights> {
        let sinter = u32::try_from(g.shared_intermediate)?;
        let shared_hidden = u32::try_from(g.hidden)?;
        Ok(w8a8::W8A8SharedWeights {
            gate_codes: weight_view::<u8, 2>(
                &self.shared_gate_codes,
                s,
                [sinter, shared_hidden],
                "shared gate_codes",
            )?,
            gate_scales: weight_view::<u8, 2>(
                &self.shared_gate_scales,
                s,
                [
                    sinter.div_ceil(w8a8::W8A8_SCALE_BLOCK),
                    shared_hidden / w8a8::W8A8_SCALE_BLOCK,
                ],
                "shared gate_scales",
            )?,
            up_codes: weight_view::<u8, 2>(
                &self.shared_up_codes,
                s,
                [sinter, shared_hidden],
                "shared up_codes",
            )?,
            up_scales: weight_view::<u8, 2>(
                &self.shared_up_scales,
                s,
                [
                    sinter.div_ceil(w8a8::W8A8_SCALE_BLOCK),
                    shared_hidden / w8a8::W8A8_SCALE_BLOCK,
                ],
                "shared up_scales",
            )?,
            down_codes: weight_view::<u8, 2>(
                &self.shared_down_codes,
                s,
                [shared_hidden, sinter],
                "shared down_codes",
            )?,
            down_scales: weight_view::<u8, 2>(
                &self.shared_down_scales,
                s,
                [
                    shared_hidden.div_ceil(w8a8::W8A8_SCALE_BLOCK),
                    sinter / w8a8::W8A8_SCALE_BLOCK,
                ],
                "shared down_scales",
            )?,
        })
    }
}

pub(super) struct SharedPrefill {
    layers: Vec<Vec<w8a8::SharedPrefillPlan>>,
    _workspace: w8a8::SharedPrefillWorkspace,
}

#[cfg(feature = "cuda")]
pub(super) fn half_last_logits(
    blas: &Blas,
    s: &Arc<CudaStream>,
    operands: (&CudaSlice<bf16>, &CudaSlice<bf16>),
    shape: (usize, usize, usize),
    logits: &mut CudaSlice<f32>,
) -> Result<()> {
    let (x, weight) = operands;
    let (rows, hidden, vocab) = shape;
    let elements = rows
        .checked_mul(hidden)
        .context("DeepSeek head input span")?;
    ensure!(
        rows != 0
            && hidden != 0
            && vocab != 0
            && elements <= x.len()
            && weight.len()
                == hidden
                    .checked_mul(vocab)
                    .context("DeepSeek head weight span")?
            && logits.len() == vocab,
        "DeepSeek last-head extent differs"
    );
    let (h, v) = (u32::try_from(hidden)?, u32::try_from(vocab)?);
    blas.linear_wide_f32(
        view(weight, s, 0, [v, h], [hidden as u64, 1])?,
        view(x, s, elements - hidden, [1, h], [hidden as u64, 1])?,
        &mut TensorMut(view(logits, s, 0, [1, v], [vocab as u64, 1])?),
    )
}

#[cfg(feature = "cuda")]
pub(super) struct BackboneHalfRms {
    pub(super) ordinary_head: bool,
    kernel: crate::backend::gpu::CudaFunction,
    pub(super) fault: CudaSlice<u32>,
}

#[cfg(feature = "cuda")]
impl BackboneHalfRms {
    pub(super) fn new(
        ctx: &Arc<CudaContext>,
        s: &Arc<CudaStream>,
        ordinary_head: bool,
    ) -> Result<Self> {
        Ok(Self {
            ordinary_head,
            kernel: crate::backend::gpu::cubin::module(ctx, "q38_common")?
                .load_function("rms_bf16_io_half_gain")?,
            fault: s.alloc_zeros(1)?,
        })
    }

    pub(super) fn run(
        &self,
        s: &Arc<CudaStream>,
        seq: SeqRef,
        x: &CudaSlice<bf16>,
        gain: Tensor<bf16, 1>,
        y: &mut CudaSlice<bf16>,
        output: (usize, f32, bool),
    ) -> Result<()> {
        let (rows, eps, physical_half) = output;
        ensure!(eps.is_finite() && eps > 0.0, "invalid RMS epsilon");
        ensure!(gain.stride == [1], "RMS gain must be contiguous");
        u32::try_from(rows).context("RMS row count exceeds CUDA grid range")?;
        seq.validate()?;
        gain.validate()?;
        let width = gain.shape[0];
        let elements = rows
            .checked_mul(width as usize)
            .context("RMS span overflow")?;
        ensure!(
            width > 0 && rows > 0 && x.len() >= elements && y.len() >= elements,
            "RMS span exceeds storage"
        );
        unsafe {
            s.launch_builder(&self.kernel)
                .arg(x)
                .arg(&gain.ptr)
                .arg(y)
                .arg(&seq.ptr)
                .arg(&width)
                .arg(&eps)
                .arg(&u32::from(physical_half))
                .arg(&self.fault)
                .launch(crate::backend::gpu::ops::common::grid(rows, 256))?;
        }
        Ok(())
    }

    pub(super) fn clear_fault(&mut self, s: &Arc<CudaStream>) -> Result<()> {
        s.memset_zeros(&mut self.fault)?;
        Ok(())
    }

    pub(super) fn check(&mut self, s: &Arc<CudaStream>) -> Result<()> {
        let flags = s.clone_dtoh(&self.fault)?[0];
        if flags != 0 {
            self.clear_fault(s)?;
            anyhow::bail!(
                "DeepSeek RMS activation is non-finite or above FP16 range (flags {flags})"
            );
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
pub(super) fn stage_backbone_rms_gain<T: crate::backend::gpu::DeviceRepr>(
    mapped: &crate::format::checkpoint::MappedCheckpoint,
    name: &str,
    dst: &mut CudaSlice<T>,
    s: &Arc<CudaStream>,
) -> Result<()> {
    let tensor = mapped.tensor(name)?;
    let bytes = tensor.data();
    ensure!(
        tensor.dtype() == safetensors::Dtype::BF16
            && tensor.shape().len() == 1
            && bytes.len() == dst.len() * std::mem::size_of::<T>(),
        "RMS gain extent differs for {name}"
    );
    let mut words = bytes.to_vec();
    crate::format::tensors::bf16_weight_to_fp16(name, &mut words, false)?;
    // The gain allocation has this exact byte extent.
    let mut view = unsafe { dst.transmute_mut::<u8>(words.len()) }.context("RMS gain span")?;
    s.memcpy_htod(&words, &mut view)?;
    Ok(())
}

/// Native W4A8 routed experts, W8A8 shared expert and FP32 combine.
/// Routing IDs and weights cross to host at each tier-service boundary.
pub struct DeepseekFfn {
    #[cfg(feature = "cuda")]
    pub(super) half_rms: Option<BackboneHalfRms>,
    route: RouteOps,
    experts: w4a8::MoeExpertW4A8,
    shared: w8a8::MoeSharedW8A8,
    pub(super) prefill: Option<SharedPrefill>,
    combine: CombineOps,
    common: CommonOpsRef,
    pub(super) geometry: FfnGeometry,
    pub(super) layers: Vec<Option<LayerFfn>>,
    rows: usize,
    pub(super) logits: CudaSlice<f32>,
    pub(super) ids: CudaSlice<i32>,
    pub(super) route_weights: CudaSlice<f32>,
    #[cfg(feature = "cuda")]
    pub(super) half_router:
        Option<crate::backend::gpu::engine::models::deepseek::half_input::CheckedHalfInput>,
    pub(super) contributions: CudaSlice<bf16>,
    pub(super) shared_out: CudaSlice<bf16>,
    routed_scratch: CudaSlice<u8>,
    shared_scratch: CudaSlice<u8>,
    #[cfg(test)]
    capture_projections: bool,
    #[cfg(test)]
    pub(super) projected_routed: Option<CudaSlice<bf16>>,
    #[cfg(test)]
    pub(super) projected_shared: Option<CudaSlice<bf16>>,
    eps: f32,
    pub(super) tiered: bool,
    route_readback: Option<RouteReadback>,
    #[cfg(feature = "cuda")]
    pub(in crate::backend::gpu) graphs: Vec<(CudaGraph, CudaGraph)>,
    #[cfg(feature = "cuda")]
    pub(super) verify_graphs: std::collections::BTreeMap<usize, Vec<(CudaGraph, CudaGraph)>>,
}

pub(super) struct RouteReadback {
    ids: crate::backend::gpu::PinnedHostSlice<i32>,
    weights: crate::backend::gpu::PinnedHostSlice<f32>,
    pub(super) destinations: (*mut i32, *mut f32),
}

impl RouteReadback {
    pub(super) fn new(s: &Arc<CudaStream>, rows: usize, top_k: usize) -> Result<Self> {
        let choices = rows
            .checked_mul(top_k)
            .filter(|&v| v > 0)
            .context("route receipt capacity")?;
        let mut ids = crate::backend::gpu::copy::pinned_zeros(s.context(), choices)?;
        let mut weights = crate::backend::gpu::copy::pinned_zeros(s.context(), choices)?;
        let destinations = (ids.as_mut_ptr()?, weights.as_mut_ptr()?);
        Ok(Self {
            ids,
            weights,
            destinations,
        })
    }

    pub(super) fn read(
        &mut self,
        s: &Arc<CudaStream>,
        ids: &CudaSlice<i32>,
        weights: &CudaSlice<f32>,
        count: usize,
    ) -> Result<(&[i32], &[f32])> {
        ensure!(
            count > 0
                && count <= self.ids.len()
                && count <= self.weights.len()
                && count <= ids.len()
                && count <= weights.len(),
            "live route choices exceed readback capacity"
        );
        let (id_ptr, id_guard) = ids.device_ptr(s);
        let (weight_ptr, weight_guard) = weights.device_ptr(s);
        let _source_reads = (id_guard, weight_guard);
        // The pinned owners move with their addresses. Each call drains both writes before releasing the exclusive borrow.
        let (id_out, weight_out) = unsafe {
            (
                std::slice::from_raw_parts_mut(self.destinations.0, count),
                std::slice::from_raw_parts_mut(self.destinations.1, count),
            )
        };
        let copied = unsafe {
            crate::backend::gpu::copy::dtoh_async(id_out, id_ptr, s)
                .and_then(|()| crate::backend::gpu::copy::dtoh_async(weight_out, weight_ptr, s))
        };
        let drained = s.synchronize();
        copied?;
        drained?;
        Ok((id_out, weight_out))
    }
}

pub(super) struct DeepseekFfnRun<'a> {
    pub(super) prefill: bool,
    pub(super) s: &'a Arc<CudaStream>,
    pub(super) rows: usize,
    pub(super) route_rows: usize,
    pub(super) x: &'a CudaSlice<bf16>,
    pub(super) out: &'a mut CudaSlice<bf16>,
    pub(super) layer: usize,
    pub(super) accumulator: Accumulator,
    pub(super) tier: Option<&'a mut crate::backend::gpu::engine::moe::Slots>,
    #[cfg(test)]
    pub(super) fixed_routes: Option<(Vec<i32>, Vec<f32>)>,
}

/// One RMS-norm stage call over the engine work buffers.
pub(crate) struct NormStep<'a> {
    pub(crate) seq: SeqRef,
    pub(crate) rows: usize,
    pub(crate) x: &'a CudaSlice<bf16>,
    pub(crate) n: &'a mut CudaSlice<bf16>,
    pub(crate) layer: usize,
    pub(crate) post: bool,
}

/// Test view of one wo_b weight row and the projection input it consumes.
#[cfg(test)]
pub(crate) struct WoBRow {
    pub act_codes: Vec<u8>,
    pub act_scales: Vec<u8>,
    pub w_codes: Vec<u8>,
    pub w_scales: Vec<u8>,
}

#[cfg(test)]
pub(crate) struct RecordedWindowReplay<'a> {
    pub(crate) s: &'a Arc<CudaStream>,
    pub(crate) blas: &'a Blas,
    pub(crate) ring: &'a mut LatentRing,
    pub(crate) layer: usize,
    pub(crate) position: usize,
    pub(crate) q: &'a CudaSlice<bf16>,
    pub(crate) codes: &'a [u8],
    pub(crate) scales: &'a [u8],
    pub(crate) out: &'a mut CudaSlice<bf16>,
}

/// Test view of the FFN stage buffers.
#[cfg(test)]
pub(crate) struct StageBuffers<'a> {
    pub(crate) logits: &'a CudaSlice<f32>,
    pub(crate) ids: &'a CudaSlice<i32>,
    pub(crate) route_weights: &'a CudaSlice<f32>,
    pub(crate) contributions: &'a CudaSlice<bf16>,
    pub(crate) shared_out: &'a CudaSlice<bf16>,
}
