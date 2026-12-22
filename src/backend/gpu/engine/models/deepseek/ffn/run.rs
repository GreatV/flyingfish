use super::*;

impl DeepseekFfn {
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
    pub(in crate::backend::gpu::engine::models::deepseek) fn take_replay_graphs(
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
    pub(in crate::backend::gpu::engine::models::deepseek) fn route_only(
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

    pub(in crate::backend::gpu::engine::models::deepseek) fn select_only<
        const LITERAL_THREE: bool,
    >(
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

    pub(in crate::backend::gpu::engine::models::deepseek) fn run_with_tier(
        &mut self,
        run: DeepseekFfnRun<'_>,
    ) -> Result<()> {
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
        let route_range = crate::backend::gpu::profile::Range::new(true, c"D1 FFN route");
        self.route_only(s, rows, x, layer, route_rows)?;
        #[cfg(all(test, feature = "cuda"))]
        drop(route_range);
        #[cfg(all(test, feature = "cuda"))]
        let service_range = crate::backend::gpu::profile::Range::new(true, c"D1 FFN host-service");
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

    pub(in crate::backend::gpu::engine::models::deepseek) fn service_tier(
        &mut self,
        s: &Arc<CudaStream>,
        rows: usize,
        layer: usize,
        slots: &mut crate::backend::gpu::engine::moe::Slots,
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

    pub(in crate::backend::gpu::engine::models::deepseek) fn contribute<
        const ACCURATE: bool,
        const PREFILL: bool,
    >(
        &self,
        s: &Arc<CudaStream>,
        rows: usize,
        buffers: (&CudaSlice<bf16>, &mut CudaSlice<bf16>),
        layer: usize,
        accumulator: Accumulator,
        mut tier: Option<&mut crate::backend::gpu::engine::moe::Slots>,
    ) -> Result<()> {
        #[cfg(all(test, feature = "cuda"))]
        let _contribution_range =
            crate::backend::gpu::profile::Range::new(true, c"D1 FFN contribution");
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
    pub(in crate::backend::gpu::engine::models::deepseek) fn set_projection_capture(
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
