use super::*;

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
            kernel: crate::backend::cuda::cubin::module(ctx, "q38_common")?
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
                .launch(crate::backend::cuda::ops::common::grid(rows, 256))?;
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
        Option<crate::backend::cuda::engine::models::deepseek::half_input::CheckedHalfInput>,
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
    pub(in crate::backend::cuda) graphs: Vec<(CudaGraph, CudaGraph)>,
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
        let mut ids = crate::backend::cuda::copy::pinned_zeros(s.context(), choices)?;
        let mut weights = crate::backend::cuda::copy::pinned_zeros(s.context(), choices)?;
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
            crate::backend::cuda::copy::dtoh_async(id_out, id_ptr, s)
                .and_then(|()| crate::backend::cuda::copy::dtoh_async(weight_out, weight_ptr, s))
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
    pub(super) tier: Option<&'a mut crate::backend::cuda::engine::moe::Slots>,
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

impl DeepseekFfn {
    /// Allocates the runtime for `layers` layers and `rows` decode rows; the
    /// per-layer weights are bound separately.
    pub fn new(
        ctx: &Arc<CudaContext>,
        s: &Arc<CudaStream>,
        spec: &ModelSpec,
        layers: usize,
        rows: usize,
    ) -> Result<Self> {
        let ds = spec
            .deepseek_v41
            .as_ref()
            .context("DeepSeek-V4.1 geometry missing")?;
        ensure!(
            layers > 0 && layers <= ds.num_hidden_layers as usize,
            "DeepSeek-V4.1 FFN layer count {layers} is zero or exceeds the depth {}",
            ds.num_hidden_layers
        );
        let mut scope = crate::experts::catalogue::ExpertGeometry::from_model(spec)?;
        scope.layers = u32::try_from(layers)?;
        Self::new_scoped(ctx, s, spec, scope, rows)
    }

    pub(super) fn new_scoped(
        ctx: &Arc<CudaContext>,
        s: &Arc<CudaStream>,
        spec: &ModelSpec,
        scope: crate::experts::catalogue::ExpertGeometry,
        rows: usize,
    ) -> Result<Self> {
        let mut geometry = FfnGeometry::new(spec)?;
        ensure!(
            scope.layers > 0
                && scope.hidden as usize == geometry.hidden
                && scope.intermediate as usize == geometry.expert_intermediate
                && scope.experts > 0
                && scope.experts <= 1024
                && scope.top_k > 0
                && scope.top_k <= scope.experts
                && scope.top_k <= 32,
            "scoped FFN geometry mismatch"
        );
        geometry.experts = scope.experts as usize;
        geometry.top_k = scope.top_k as usize;
        let layers = scope.layers as usize;
        ensure!(
            rows > 0,
            "DeepSeek-V4.1 FFN needs at least one row (workspace capacity)"
        );
        let route = RouteOps::new(ctx, s, geometry.experts as u32, rows)?;
        let experts = geometry.experts;
        let top_k = geometry.top_k;
        let hidden = geometry.hidden;
        let shared_intermediate = geometry.shared_intermediate;
        let expert_intermediate = geometry.expert_intermediate;
        Ok(Self {
            #[cfg(feature = "cuda")]
            half_rms: None,
            #[cfg(feature = "cuda")]
            graphs: Vec::new(),
            #[cfg(feature = "cuda")]
            verify_graphs: std::collections::BTreeMap::new(),
            route,
            experts: w4a8::MoeExpertW4A8::new(ctx)?,
            shared: w8a8::MoeSharedW8A8::new(ctx)?,
            prefill: None,
            combine: CombineOps::new(ctx)?,
            common: CommonOpsRef::new_with_swiglu_rounding(
                ctx,
                crate::model_spec::SwigluRounding::ClampedTwice,
                spec.swiglu_limit(),
            )?,
            geometry,
            layers: (0..layers).map(|_| None).collect(),
            rows,
            logits: s.alloc_zeros(rows * experts)?,
            ids: s.alloc_zeros(rows * top_k)?,
            route_weights: s.alloc_zeros(rows * top_k)?,
            contributions: s.alloc_zeros(rows * top_k * hidden)?,
            shared_out: s.alloc_zeros(rows * hidden)?,
            #[cfg(test)]
            capture_projections: false,
            #[cfg(test)]
            projected_routed: None,
            #[cfg(test)]
            projected_shared: None,
            routed_scratch: s.alloc_zeros(
                usize::try_from(w4a8::scratch_bytes(
                    hidden as u32,
                    expert_intermediate as u32,
                ))?
                .max(1),
            )?,
            shared_scratch: s.alloc_zeros(
                usize::try_from(w8a8::scratch_bytes(
                    hidden as u32,
                    shared_intermediate as u32,
                ))?
                .max(1),
            )?,
            #[cfg(feature = "cuda")]
            half_router: None,
            tiered: false,
            route_readback: None,
            eps: spec.rms_eps,
        })
    }

    pub(super) fn prefill_plans(
        &self,
        s: &Arc<CudaStream>,
        fp8: &crate::backend::cuda::ops::linear::Fp8Ops,
        output: &CudaSlice<bf16>,
        capacity: usize,
    ) -> Result<Option<SharedPrefill>> {
        if capacity == 1 {
            return Ok(None);
        }
        let g = &self.geometry;
        let workspace =
            w8a8::SharedPrefillWorkspace::new(s, capacity, g.hidden, g.shared_intermediate)?;
        let hidden = u32::try_from(g.hidden)?;
        let layers = self
            .layers
            .iter()
            .enumerate()
            .map(|(layer, bound)| {
                let weights = bound
                    .as_ref()
                    .with_context(|| format!("missing shared prefill weights at layer {layer}"))?
                    .weights
                    .shared_views(s, g)?;
                (2..=capacity)
                    .map(|r| {
                        let out = view(
                            output,
                            s,
                            0,
                            [u32::try_from(r)?, hidden],
                            [u64::from(hidden), 1],
                        )?;
                        workspace.bind(s, fp8, weights, out)
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(SharedPrefill {
            layers,
            _workspace: workspace,
        }))
    }

    fn expand_bias(
        s: &Arc<CudaStream>,
        bias: &[f32],
        experts: usize,
        rows: usize,
    ) -> Result<CudaSlice<f32>> {
        let expanded: Vec<f32> = bias.iter().copied().cycle().take(rows * experts).collect();
        let mut slice = s.alloc_zeros(rows * experts)?;
        s.memcpy_htod(&expanded, &mut slice.slice_mut(..))?;
        Ok(slice)
    }

    /// Binds the shared FFN weight bytes of one layer.
    pub fn bind_layer(
        &mut self,
        s: &Arc<CudaStream>,
        layer: usize,
        weights: FfnWeights,
    ) -> Result<()> {
        ensure!(
            layer < self.layers.len(),
            "DeepSeek-V4.1 FFN layer {layer} is outside the bound {} layers",
            self.layers.len()
        );
        let g = &self.geometry;
        // The byte list follows ffn_weight_extents order.
        for ((name, expected), bytes) in g.ffn_weight_extents().iter().zip([
            &weights.gate_weight,
            &weights.gate_bias,
            &weights.norm,
            &weights.post_norm,
            &weights.shared_gate_codes,
            &weights.shared_gate_scales,
            &weights.shared_up_codes,
            &weights.shared_up_scales,
            &weights.shared_down_codes,
            &weights.shared_down_scales,
        ]) {
            ensure!(
                bytes.len() == *expected,
                "DeepSeek-V4.1 FFN {name} holds {} bytes; the bound geometry needs {expected}",
                bytes.len()
            );
        }
        let raw: Vec<u8> = s.clone_dtoh(&weights.gate_bias)?;
        let gate_bias: Vec<f32> = (0..raw.len())
            .step_by(4)
            .map(|i| f32::from_le_bytes(raw[i..i + 4].try_into().expect("f32 bytes")))
            .collect();
        ensure!(
            gate_bias.iter().all(|v| v.is_finite()),
            "DeepSeek-V4.1 FFN gate_bias holds a non-finite entry"
        );
        let bias_expanded = Self::expand_bias(s, &gate_bias, g.experts, self.rows)?;
        self.prefill = None;
        self.layers[layer] = Some(LayerFfn {
            weights,
            routed: (0..g.experts).map(|_| None).collect(),
            gate_bias,
            bias_expanded,
            slots: None,
            slot_valid: s.alloc_zeros(g.experts)?,
        });
        Ok(())
    }

    /// Binds the W4A8 weight bytes of one routed expert of one layer.
    pub fn bind_routed(
        &mut self,
        layer: usize,
        expert: usize,
        weights: RoutedExpertWeights,
    ) -> Result<()> {
        let g = &self.geometry;
        ensure!(
            expert < g.experts,
            "DeepSeek-V4.1 routed expert id {expert} is outside the catalogue {}",
            g.experts
        );
        let bound = self
            .layers
            .get_mut(layer)
            .with_context(|| format!("DeepSeek-V4.1 FFN layer {layer} has no bound weights"))?
            .as_mut()
            .with_context(|| format!("DeepSeek-V4.1 FFN layer {layer} has no bound weights"))?;
        // The byte list follows routed_weight_extents order.
        for ((name, expected), bytes) in g.routed_weight_extents().iter().zip([
            &weights.gate_codes,
            &weights.gate_scales,
            &weights.up_codes,
            &weights.up_scales,
            &weights.down_codes,
            &weights.down_scales,
        ]) {
            ensure!(
                bytes.len() == *expected,
                "DeepSeek-V4.1 FFN routed {name} holds {} bytes; the bound geometry needs {expected}",
                bytes.len()
            );
        }
        bound.routed[expert] = Some(weights);
        bound.slots = None;
        Ok(())
    }

    /// Builds the device dispatch tables (`[experts, 6]` weight addresses and
    /// the residency mask) of every layer with bound routed weights, from the
    /// bound weights alone. Required after the last `bind_routed` of a layer
    /// before the first decode; an unbound routed id keeps a zero valid entry
    /// and traps the decode launch.
    pub fn finish_routed(&mut self, s: &Arc<CudaStream>) -> Result<()> {
        let g = &self.geometry;
        for (layer, bound) in self.layers.iter_mut().enumerate() {
            let Some(bound) = bound.as_mut() else {
                continue;
            };
            ensure!(
                bound.routed.iter().any(|slot| slot.is_some()),
                "DeepSeek-V4.1 FFN layer {layer} has no bound routed experts; the tiered expert service is not bound"
            );
            let mut valid: Vec<u32> = Vec::with_capacity(g.experts);
            let mut table: Vec<u64> = Vec::with_capacity(g.experts * w4a8::W4A8_SLOT_POINTERS);
            for (expert, slot) in bound.routed.iter().enumerate() {
                let Some(weights) = slot.as_ref() else {
                    valid.push(0);
                    table.extend(std::iter::repeat_n(0, w4a8::W4A8_SLOT_POINTERS));
                    continue;
                };
                let weights = Self::routed_views(s, weights, g)?;
                for tensor in [
                    &weights.gate_codes,
                    &weights.gate_scales,
                    &weights.up_codes,
                    &weights.up_scales,
                    &weights.down_codes,
                    &weights.down_scales,
                ] {
                    ensure!(
                        tensor.ptr != 0,
                        "DeepSeek-V4.1 FFN layer {layer} expert {expert} slot holds a null weight address"
                    );
                }
                valid.push(1);
                table.extend([
                    weights.gate_codes.ptr,
                    weights.gate_scales.ptr,
                    weights.up_codes.ptr,
                    weights.up_scales.ptr,
                    weights.down_codes.ptr,
                    weights.down_scales.ptr,
                ]);
            }
            s.memcpy_htod(&valid, &mut bound.slot_valid.slice_mut(..))?;
            bound.slots = Some(s.clone_htod(&table)?);
        }
        Ok(())
    }

    pub fn bind_tier(&mut self, s: &Arc<CudaStream>) -> Result<()> {
        let g = &self.geometry;
        for bound in &mut self.layers {
            let bound = bound
                .as_mut()
                .context("DeepSeek-V4.1 FFN layer has no bound weights")?;
            bound.routed.clear();
            bound.slots = Some(s.alloc_zeros(g.experts * w4a8::W4A8_SLOT_POINTERS)?);
            s.memset_zeros(&mut bound.slot_valid.slice_mut(..))?;
        }
        self.route_readback = Some(RouteReadback::new(s, self.rows, g.top_k)?);
        self.tiered = true;
        Ok(())
    }

    pub(super) fn sync_tier(
        &mut self,
        s: &Arc<CudaStream>,
        layer: usize,
        slots: &crate::backend::cuda::engine::moe::Slots,
    ) -> Result<()> {
        let layer_u32 = u32::try_from(layer).context("DeepSeek-V4.1 tier layer overflow")?;
        let (table, valid) = slots.native_dispatch(layer_u32)?;
        let bound = self
            .layers
            .get_mut(layer)
            .with_context(|| format!("DeepSeek-V4.1 FFN layer {layer} has no bound weights"))?
            .as_mut()
            .with_context(|| format!("DeepSeek-V4.1 FFN layer {layer} has no bound weights"))?;
        let slot_table = bound
            .slots
            .as_mut()
            .context("DeepSeek-V4.1 tier dispatch table missing")?;
        s.memcpy_htod(&table, &mut slot_table.slice_mut(..))?;
        s.memcpy_htod(&valid, &mut bound.slot_valid.slice_mut(..))?;
        Ok(())
    }

    /// The device dispatch table of one layer; visible to the gates for the
    /// residency and pointer-table controls.
    #[cfg(test)]
    pub(crate) fn routed_slots(&self, layer: usize) -> Result<(&CudaSlice<u64>, &CudaSlice<u32>)> {
        let bound = self
            .layers
            .get(layer)
            .with_context(|| format!("DeepSeek-V4.1 FFN layer {layer} has no bound weights"))?
            .as_ref()
            .with_context(|| format!("DeepSeek-V4.1 FFN layer {layer} has no bound weights"))?;
        let slots = bound.slots.as_ref().context(
            "DeepSeek-V4.1 FFN routed dispatch tables are not built; call finish_routed",
        )?;
        Ok((slots, &bound.slot_valid))
    }

    /// Reallocates the per-row scratch for a larger workspace; the weights
    /// are retained and the router bias expansion is rebuilt per layer.
    pub(in crate::backend::cuda) fn grow(
        &mut self,
        s: &Arc<CudaStream>,
        rows: usize,
        fp8: Option<&crate::backend::cuda::ops::linear::Fp8Ops>,
    ) -> Result<()> {
        ensure!(rows >= self.rows, "DeepSeek-V4.1 FFN rows cannot shrink");
        if rows == self.rows {
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        ensure!(
            self.graphs.is_empty() && self.verify_graphs.is_empty(),
            "DeepSeek graph workspace growth requires setup rebinding"
        );
        ensure!(
            self.prefill.is_none() || fp8.is_some(),
            "shared prefill growth requires its projection binding"
        );
        let g = &self.geometry;
        let output = s.alloc_zeros(
            rows.checked_mul(g.hidden)
                .context("shared output size overflow")?,
        )?;
        let prefill = match fp8 {
            Some(ops) => self.prefill_plans(s, ops, &output, rows)?,
            None => None,
        };
        for layer in self.layers.iter_mut().flatten() {
            layer.bias_expanded = Self::expand_bias(s, &layer.gate_bias, g.experts, rows)?;
        }
        self.logits = s.alloc_zeros(rows * g.experts)?;
        #[cfg(feature = "cuda")]
        if let Some(cast) = &mut self.half_router {
            cast.input = s.alloc_zeros(
                rows.checked_mul(g.hidden)
                    .context("router activation extent")?,
            )?;
        }
        self.ids = s.alloc_zeros(rows * g.top_k)?;
        self.route_weights = s.alloc_zeros(rows * g.top_k)?;
        self.contributions = s.alloc_zeros(rows * g.top_k * g.hidden)?;
        self.prefill = prefill;
        self.shared_out = output;
        if self.tiered {
            self.route_readback = Some(RouteReadback::new(s, rows, g.top_k)?);
        }
        self.rows = rows;
        Ok(())
    }

    fn routed_views(
        s: &Arc<CudaStream>,
        weights: &RoutedExpertWeights,
        g: &FfnGeometry,
    ) -> Result<w4a8::W4A8ExpertWeights> {
        let inter = g.expert_intermediate as u32;
        let hidden = g.hidden as u32;
        Ok(w4a8::W4A8ExpertWeights {
            gate_codes: weight_view::<u8, 2>(
                &weights.gate_codes,
                s,
                [inter, hidden / 2],
                "routed gate_codes",
            )?,
            gate_scales: weight_view::<u8, 2>(
                &weights.gate_scales,
                s,
                [inter, hidden / w4a8::W4A8_SCALE_BLOCK],
                "routed gate_scales",
            )?,
            up_codes: weight_view::<u8, 2>(
                &weights.up_codes,
                s,
                [inter, hidden / 2],
                "routed up_codes",
            )?,
            up_scales: weight_view::<u8, 2>(
                &weights.up_scales,
                s,
                [inter, hidden / w4a8::W4A8_SCALE_BLOCK],
                "routed up_scales",
            )?,
            down_codes: weight_view::<u8, 2>(
                &weights.down_codes,
                s,
                [hidden, inter / 2],
                "routed down_codes",
            )?,
            down_scales: weight_view::<u8, 2>(
                &weights.down_scales,
                s,
                [hidden, inter / w4a8::W4A8_SCALE_BLOCK],
                "routed down_scales",
            )?,
        })
    }

    /// Plain RMS of `x` into `n` with the layer's sublayer norm weight; the
    /// model definition Block.forward norm applies to the hc_pre collapse
    /// with no residual re-add (the stream carries the residual).
    pub(crate) fn norm(&self, s: &Arc<CudaStream>, step: NormStep<'_>) -> Result<()> {
        let NormStep {
            seq,
            rows,
            x,
            n,
            layer,
            post,
        } = step;
        let g = &self.geometry;
        ensure!(
            rows >= 1 && rows <= self.rows,
            "DeepSeek-V4.1 FFN rows {rows} are outside the runtime capacity {}",
            self.rows
        );
        ensure!(
            x.len() >= rows * g.hidden && n.len() >= rows * g.hidden,
            "DeepSeek-V4.1 FFN work buffers do not hold {rows} rows"
        );
        let bound = self
            .layers
            .get(layer)
            .with_context(|| format!("DeepSeek-V4.1 FFN layer {layer} has no bound weights"))?
            .as_ref()
            .with_context(|| format!("DeepSeek-V4.1 FFN layer {layer} has no bound weights"))?;
        let (name, bytes) = if post {
            ("post_norm", &bound.weights.post_norm)
        } else {
            ("norm", &bound.weights.norm)
        };
        let weight = weight_view::<bf16, 1>(bytes, s, [g.hidden as u32], name)?;
        #[cfg(feature = "cuda")]
        if let Some(rms) = &self.half_rms {
            return rms.run(s, seq, x, weight, n, (rows, self.eps, !post));
        }
        let x3 = view(
            x,
            s,
            0,
            [rows as u32, 1, g.hidden as u32],
            [g.hidden as u64, g.hidden as u64, 1],
        )?;
        let mut n3 = TensorMut(view(
            n,
            s,
            0,
            [rows as u32, 1, g.hidden as u32],
            [g.hidden as u64, g.hidden as u64, 1],
        )?);
        let domain = RowDomain {
            meta: seq,
            row_base: 0,
            row_capacity: rows as u32,
        };
        self.common.norm.rms_with(
            s,
            domain,
            x3,
            weight,
            &mut n3,
            RmsOptions {
                mode: RmsMode::Unrounded,
                eps: self.eps,
            },
        )
    }

    /// Model-final RMS of the head-collapsed rows with the global norm
    /// weight (model.py:1271 norm after hc_head).
    pub(crate) fn final_norm(
        &self,
        s: &Arc<CudaStream>,
        seq: SeqRef,
        rows: usize,
        x: &CudaSlice<bf16>,
        weight: &CudaSlice<bf16>,
        n: &mut CudaSlice<bf16>,
    ) -> Result<()> {
        let g = &self.geometry;
        ensure!(
            rows >= 1 && rows <= self.rows,
            "DeepSeek-V4.1 final norm rows {rows} are outside the runtime capacity {}",
            self.rows
        );
        ensure!(
            x.len() >= rows * g.hidden && n.len() >= rows * g.hidden,
            "DeepSeek-V4.1 final norm work buffers do not hold {rows} rows"
        );
        let weight = view(weight, s, 0, [g.hidden as u32], [1])?;
        #[cfg(feature = "cuda")]
        if let Some(rms) = &self.half_rms {
            return rms.run(s, seq, x, weight, n, (rows, self.eps, rms.ordinary_head));
        }
        let x3 = view(
            x,
            s,
            0,
            [rows as u32, 1, g.hidden as u32],
            [g.hidden as u64, g.hidden as u64, 1],
        )?;
        let mut n3 = TensorMut(view(
            n,
            s,
            0,
            [rows as u32, 1, g.hidden as u32],
            [g.hidden as u64, g.hidden as u64, 1],
        )?);
        let domain = RowDomain {
            meta: seq,
            row_base: 0,
            row_capacity: rows as u32,
        };
        self.common.norm.rms_with(
            s,
            domain,
            x3,
            weight,
            &mut n3,
            RmsOptions {
                mode: RmsMode::Unrounded,
                eps: self.eps,
            },
        )
    }

    #[cfg(feature = "cuda")]
    pub(super) fn take_replay_graphs(
        &mut self,
        rows: usize,
        layers: usize,
        preflight: impl FnOnce() -> Result<()>,
    ) -> Result<Vec<(CudaGraph, CudaGraph)>> {
        let bank = if rows == 1 {
            &mut self.graphs
        } else {
            self.verify_graphs
                .get_mut(&rows)
                .context("DeepSeek verify graph shape missing")?
        };
        ensure!(
            layers > 0 && bank.len() == layers,
            "DeepSeek decode graphs are not captured"
        );
        preflight()?;
        Ok(std::mem::take(bank))
    }

    /// One decode step of `rows` rows (model definition MoE.forward over the
    /// normed input): router logits, top-k route, routed experts, shared
    /// expert, FP32 combine.
    pub(super) fn route_only(
        &mut self,
        s: &Arc<CudaStream>,
        rows: usize,
        x: &CudaSlice<bf16>,
        layer: usize,
        route_rows: usize,
    ) -> Result<()> {
        ensure!(
            route_rows > 0 && route_rows <= rows && rows <= self.rows,
            "router row extent"
        );
        let g = &self.geometry;
        let bound = self
            .layers
            .get(layer)
            .with_context(|| format!("DeepSeek-V4.1 FFN layer {layer} has no bound weights"))?
            .as_ref()
            .with_context(|| format!("DeepSeek-V4.1 FFN layer {layer} has no bound weights"))?;
        let router = weight_view::<bf16, 2>(
            &bound.weights.gate_weight,
            s,
            [g.experts as u32, g.hidden as u32],
            "gate_weight",
        )?;
        #[cfg(feature = "cuda")]
        let physical = self.half_router.is_some();
        #[cfg(feature = "cuda")]
        let x = if let Some(cast) = &mut self.half_router {
            cast.activation(
                s,
                x,
                0,
                rows.checked_mul(g.hidden)
                    .context("router activation extent")?,
            )?;
            if s.capture_status()?
                == cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
            {
                cast.check(s, "DeepSeek router activation")?;
            }
            &cast.input
        } else {
            x
        };
        for first in (0..rows).step_by(route_rows) {
            let count = route_rows.min(rows - first);
            let input = view(
                x,
                s,
                first * g.hidden,
                [count as u32, g.hidden as u32],
                [g.hidden as u64, 1],
            )?;
            let mut logits = TensorMut(view(
                &self.logits,
                s,
                first * g.experts,
                [count as u32, g.experts as u32],
                [g.experts as u64, 1],
            )?);
            #[cfg(feature = "cuda")]
            if physical {
                self.route.half_logits_f32(s, input, router, &mut logits)?;
                continue;
            }
            self.route.logits_f32(s, input, router, &mut logits)?;
        }
        self.select_only::<false>(s, rows, layer)
    }

    pub(super) fn select_only<const LITERAL_THREE: bool>(
        &self,
        s: &Arc<CudaStream>,
        rows: usize,
        layer: usize,
    ) -> Result<()> {
        let g = &self.geometry;
        let bound = self
            .layers
            .get(layer)
            .and_then(Option::as_ref)
            .context("route selection weights missing")?;
        let logits = view(
            &self.logits,
            s,
            0,
            [rows as u32, g.experts as u32],
            [g.experts as u64, 1],
        )?;
        let bias = view(
            &bound.bias_expanded,
            s,
            0,
            [rows as u32, g.experts as u32],
            [g.experts as u64, 1],
        )?;
        let mut ids = TensorMut(view(
            &self.ids,
            s,
            0,
            [rows as u32, g.top_k as u32],
            [g.top_k as u64, 1],
        )?);
        let mut route_weights = TensorMut(view(
            &self.route_weights,
            s,
            0,
            [rows as u32, g.top_k as u32],
            [g.top_k as u64, 1],
        )?);
        self.route.topk_noaux_f32::<_, LITERAL_THREE>(
            logits,
            Some(bias),
            &mut ids,
            &mut route_weights,
            g.score,
            g.routed_scaling,
        )
    }

    #[cfg(test)]
    pub(crate) fn run(
        &mut self,
        s: &Arc<CudaStream>,
        rows: usize,
        x: &CudaSlice<bf16>,
        out: &mut CudaSlice<bf16>,
        layer: usize,
        accumulator: Accumulator,
    ) -> Result<()> {
        self.run_with_tier(DeepseekFfnRun {
            prefill: false,
            s,
            rows,
            route_rows: rows,
            x,
            out,
            layer,
            accumulator,
            tier: None,
            #[cfg(test)]
            fixed_routes: None,
        })
    }

    pub(super) fn run_with_tier(&mut self, run: DeepseekFfnRun<'_>) -> Result<()> {
        let DeepseekFfnRun {
            prefill,
            s,
            rows,
            route_rows,
            x,
            out,
            layer,
            accumulator,
            mut tier,
            #[cfg(test)]
            fixed_routes,
        } = run;
        let hidden = self.geometry.hidden;
        ensure!(
            rows >= 1 && rows <= self.rows,
            "DeepSeek-V4.1 FFN rows {rows} are outside the runtime capacity {}",
            self.rows
        );
        ensure!(
            x.len() >= rows * hidden && out.len() >= rows * hidden,
            "DeepSeek-V4.1 FFN work buffers do not hold {rows} rows"
        );
        #[cfg(all(test, feature = "cuda"))]
        let route_range = crate::backend::cuda::profile::Range::new(true, c"D1 FFN route");
        self.route_only(s, rows, x, layer, route_rows)?;
        #[cfg(all(test, feature = "cuda"))]
        drop(route_range);
        #[cfg(all(test, feature = "cuda"))]
        let service_range = crate::backend::cuda::profile::Range::new(true, c"D1 FFN host-service");
        if let Some(slots) = tier.as_mut() {
            ensure!(
                self.tiered,
                "DeepSeek-V4.1 tier executor is not bound; call bind_tier"
            );
            #[cfg(test)]
            if let Some((ids, weights)) = fixed_routes {
                s.memcpy_htod(&ids, &mut self.ids.slice_mut(..ids.len()))?;
                s.memcpy_htod(&weights, &mut self.route_weights.slice_mut(..weights.len()))?;
            }
            self.service_tier(s, rows, layer, slots)?;
        }
        #[cfg(all(test, feature = "cuda"))]
        drop(service_range);
        if prefill && rows > 1 {
            self.contribute::<false, true>(s, rows, (x, out), layer, accumulator, tier)
        } else {
            self.contribute::<false, false>(s, rows, (x, out), layer, accumulator, tier)
        }
    }

    pub(super) fn service_tier(
        &mut self,
        s: &Arc<CudaStream>,
        rows: usize,
        layer: usize,
        slots: &mut crate::backend::cuda::engine::moe::Slots,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(cast) = self.half_router.as_mut() {
            cast.check(s, "DeepSeek router activation")?;
        }
        ensure!(self.tiered, "DeepSeek tier executor is not bound");
        let count = rows
            .checked_mul(self.geometry.top_k)
            .context("live route choices overflow")?;
        let (ids, weights) = self
            .route_readback
            .as_mut()
            .context("missing tier route receipt")?
            .read(s, &self.ids, &self.route_weights, count)?;
        #[cfg(test)]
        let tiers = SUPPLY_CENSUS.with(|records| -> Result<Option<Vec<u8>>> {
            if records.borrow().is_none() {
                return Ok(None);
            }
            let tiers = (0..self.geometry.experts)
                .map(|expert| {
                    Ok(
                        match slots.tier(u32::try_from(layer)?, u32::try_from(expert)?)? {
                            crate::experts::plan::Tier::Gpu => 0,
                            crate::experts::plan::Tier::Host => 1,
                            crate::experts::plan::Tier::Disk => 2,
                        },
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(Some(tiers))
        })?;
        let refills = slots.resolve_native(u32::try_from(layer)?, ids, weights)?;
        #[cfg(not(test))]
        let _ = refills;
        #[cfg(test)]
        if let Some(tiers) = tiers {
            census_record(serde_json::json!({
                "kind": "route", "experts": self.geometry.experts,
                "top_k": self.geometry.top_k, "layer": layer, "rows": rows,
                "ids": ids, "weights": weights, "tiers_before": tiers, "refills": refills,
            }));
        }
        slots.wait_refill(s)?;
        self.sync_tier(s, layer, slots)
    }

    pub(super) fn contribute<const ACCURATE: bool, const PREFILL: bool>(
        &self,
        s: &Arc<CudaStream>,
        rows: usize,
        buffers: (&CudaSlice<bf16>, &mut CudaSlice<bf16>),
        layer: usize,
        accumulator: Accumulator,
        mut tier: Option<&mut crate::backend::cuda::engine::moe::Slots>,
    ) -> Result<()> {
        #[cfg(all(test, feature = "cuda"))]
        let _contribution_range =
            crate::backend::cuda::profile::Range::new(true, c"D1 FFN contribution");
        let (x, out) = buffers;
        let hidden = self.geometry.hidden;
        ensure!(
            rows >= 1 && rows <= self.rows,
            "DeepSeek contribution rows exceed capacity"
        );
        ensure!(
            x.len() >= rows * hidden && out.len() >= rows * hidden,
            "DeepSeek contribution buffers exceed capacity"
        );
        let x2 = view(x, s, 0, [rows as u32, hidden as u32], [hidden as u64, 1])?;
        let g = &self.geometry;
        let bound = self
            .layers
            .get(layer)
            .with_context(|| format!("DeepSeek-V4.1 FFN layer {layer} has no bound weights"))?
            .as_ref()
            .with_context(|| format!("DeepSeek-V4.1 FFN layer {layer} has no bound weights"))?;
        enum SharedInput<'a> {
            Prefill(&'a w8a8::SharedPrefillPlan),
            Row(&'a w8a8::W8A8SharedWeights),
        }
        let weights;
        let shared_input = if PREFILL {
            SharedInput::Prefill(
                self.prefill
                    .as_ref()
                    .and_then(|p| p.layers.get(layer))
                    .and_then(|plans| rows.checked_sub(2).and_then(|i| plans.get(i)))
                    .context("shared expert prefill row plan is unbound")?,
            )
        } else {
            weights = bound.weights.shared_views(s, g)?;
            SharedInput::Row(&weights)
        };
        let shared_hidden = g.hidden as u32;
        let ids = TensorMut(view(
            &self.ids,
            s,
            0,
            [rows as u32, g.top_k as u32],
            [g.top_k as u64, 1],
        )?);
        let route_weights = TensorMut(view(
            &self.route_weights,
            s,
            0,
            [rows as u32, g.top_k as u32],
            [g.top_k as u64, 1],
        )?);
        let slots = bound.slots.as_ref().context(
            "DeepSeek-V4.1 FFN routed dispatch tables are not built; call finish_routed",
        )?;
        let routed_scratch_bytes = usize::try_from(w4a8::scratch_bytes(
            g.hidden as u32,
            g.expert_intermediate as u32,
        ))
        .context("DeepSeek-V4.1 routed scratch extent overflow")?;
        let shared_scratch_bytes = usize::try_from(w8a8::scratch_bytes(
            g.hidden as u32,
            g.shared_intermediate as u32,
        ))
        .context("DeepSeek-V4.1 shared scratch extent overflow")?;
        let routed_scratch = TensorMut(view(
            &self.routed_scratch,
            s,
            0,
            [u32::try_from(routed_scratch_bytes)?],
            [1],
        )?);
        let shared_scratch = TensorMut(view(
            &self.shared_scratch,
            s,
            0,
            [u32::try_from(shared_scratch_bytes)?],
            [1],
        )?);
        let routed_activation = {
            let mut contributions = TensorMut(view(
                &self.contributions,
                s,
                0,
                [rows as u32, g.top_k as u32, g.hidden as u32],
                [(g.top_k * g.hidden) as u64, g.hidden as u64, 1],
            )?);
            let dispatch = w4a8::W4A8Dispatch {
                x: x2,
                ids: ids.0,
                route_weights: route_weights.0,
                slots: view(
                    slots,
                    s,
                    0,
                    [g.experts as u32, w4a8::W4A8_SLOT_POINTERS as u32],
                    [w4a8::W4A8_SLOT_POINTERS as u64, 1],
                )?,
                slot_valid: view(&bound.slot_valid, s, 0, [g.experts as u32], [1])?,
                intermediate: g.expert_intermediate as u32,
                swiglu_limit: g.limit,
                contributions: &mut contributions,
                #[cfg(test)]
                projection_capture: self
                    .projected_routed
                    .as_ref()
                    .filter(|_| self.capture_projections)
                    .map(|data| {
                        view(
                            data,
                            s,
                            0,
                            [rows as u32, g.top_k as u32, 3, g.expert_intermediate as u32],
                            [
                                (g.top_k * 3 * g.expert_intermediate) as u64,
                                (3 * g.expert_intermediate) as u64,
                                g.expert_intermediate as u64,
                                1,
                            ],
                        )
                    })
                    .transpose()?,
            };
            self.experts
                .run_dispatch::<ACCURATE>(s, dispatch, &routed_scratch.0)?
        };
        if let Some(slots) = tier.as_mut()
            && slots.has_pool()
        {
            slots.record_all_readers(s)?;
        }
        match shared_input {
            SharedInput::Prefill(plan) => plan.run(&self.shared, s, x2, g.limit)?,
            SharedInput::Row(shared_weights) => {
                for row in 0..rows {
                    let input = w8a8::W8A8Inputs {
                        x: view(x, s, row * g.hidden, [shared_hidden], [1])?,
                        weights: shared_weights,
                        swiglu_limit: g.limit,
                        routed: routed_activation.as_ref(),
                        #[cfg(test)]
                        projection_capture: self
                            .projected_shared
                            .as_ref()
                            .filter(|_| self.capture_projections)
                            .map(|data| {
                                view(
                                    data,
                                    s,
                                    row * 3 * g.shared_intermediate,
                                    [3, u32::try_from(g.shared_intermediate)?],
                                    [g.shared_intermediate as u64, 1],
                                )
                            })
                            .transpose()?,
                    };
                    let mut shared_row = TensorMut(view(
                        &self.shared_out,
                        s,
                        row * g.hidden,
                        [shared_hidden],
                        [1],
                    )?);
                    self.shared
                        .run::<ACCURATE>(s, input, &shared_scratch.0, &mut shared_row)?;
                }
            }
        }
        let accumulator = if PREFILL && matches!(accumulator, Accumulator::Fp32) {
            Accumulator::SharedPrefill(w4a8::MoeExpertW4A8::OUTPUT_DTYPE)
        } else {
            accumulator
        };
        self.combine.combine_accum(
            s,
            &MoeCombineAccum {
                accumulator,
                contributions: view(
                    &self.contributions,
                    s,
                    0,
                    [rows as u32, g.top_k as u32, g.hidden as u32],
                    [(g.top_k * g.hidden) as u64, g.hidden as u64, 1],
                )?,
                shared_out: view(
                    &self.shared_out,
                    s,
                    0,
                    [rows as u32, g.hidden as u32],
                    [g.hidden as u64, 1],
                )?,
                y: TensorMut(view(
                    out,
                    s,
                    0,
                    [rows as u32, g.hidden as u32],
                    [g.hidden as u64, 1],
                )?),
            },
        )
    }

    /// Stage buffers visible to the gates: router logits, route outputs,
    /// per-choice contributions and the shared row.
    #[cfg(test)]
    pub(crate) fn stage_buffers(&self) -> StageBuffers<'_> {
        StageBuffers {
            logits: &self.logits,
            ids: &self.ids,
            route_weights: &self.route_weights,
            contributions: &self.contributions,
            shared_out: &self.shared_out,
        }
    }

    #[cfg(test)]
    pub(super) fn set_projection_capture(
        &mut self,
        s: &Arc<CudaStream>,
        enabled: bool,
    ) -> Result<()> {
        self.capture_projections = enabled;
        if enabled && self.projected_routed.is_none() {
            self.projected_routed = Some(s.alloc_zeros(
                self.rows * self.geometry.top_k * 3 * self.geometry.expert_intermediate,
            )?);
            self.projected_shared =
                Some(s.alloc_zeros(self.rows * 3 * self.geometry.shared_intermediate)?);
        }
        Ok(())
    }
}
