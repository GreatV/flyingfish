use super::*;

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

    pub(in crate::backend::gpu::engine::models::deepseek) fn new_scoped(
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

    pub(in crate::backend::gpu::engine::models::deepseek) fn prefill_plans(
        &self,
        s: &Arc<CudaStream>,
        fp8: &crate::backend::gpu::ops::linear::Fp8Ops,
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

    pub(in crate::backend::gpu::engine::models::deepseek) fn sync_tier(
        &mut self,
        s: &Arc<CudaStream>,
        layer: usize,
        slots: &crate::backend::gpu::engine::moe::Slots,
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
    pub(in crate::backend::gpu) fn grow(
        &mut self,
        s: &Arc<CudaStream>,
        rows: usize,
        fp8: Option<&crate::backend::gpu::ops::linear::Fp8Ops>,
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
}
