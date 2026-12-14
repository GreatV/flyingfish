//! DeepSeek-V4.1 mHC wiring: the setup binding of the shared mHC runtime
//! (F32 fn storage, Fp32 update rounding, plain comb application, the
//! carried/attention-own pre-source policy) and the operator dispatch
//! (model.py Block; mHC arXiv 2512.24880), the layer-0 Mixer stage: latent
//! projections, the sliding-window K ring and the group output projection
//! (model.py Attention.forward), and the engine load path over the audited
//! manifest (TextOnly policy): dense resident weights for every backbone
//! layer, the three runtimes and a memory-admitted routed-expert prefix.
use super::super::*;
use crate::backend::gpu::DevicePtr;
use crate::backend::gpu::contracts::Position;
use crate::backend::gpu::contracts::RowDomain;
use crate::backend::gpu::contracts::SeqRef;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::contracts::dense_layout;
use crate::backend::gpu::contracts::view;
use crate::backend::gpu::engine::mixer_state::LatentRing;
use crate::backend::gpu::ops::attention::latent_window::LatentWindowAttention;
use crate::backend::gpu::ops::attention::latent_window::LwaInputs;
use crate::backend::gpu::ops::common::CommonOpsRef;
use crate::backend::gpu::ops::common::RmsMode;
use crate::backend::gpu::ops::common::RmsOptions;
use crate::backend::gpu::ops::mhc::HcCombOrientation;
use crate::backend::gpu::ops::mhc::HcFnDtype;
use crate::backend::gpu::ops::mhc::HcParams;
use crate::backend::gpu::ops::mhc::HcRounding;
use crate::backend::gpu::ops::mhc::hc::HcBinding;
use crate::backend::gpu::ops::mhc::hc::HcRuntime;
use crate::backend::gpu::ops::mhc::hc::HcSublayerWeights;
use crate::backend::gpu::ops::moe::combine::Accumulator;
use crate::backend::gpu::ops::moe::combine::CombineOps;
use crate::backend::gpu::ops::moe::combine::MoeCombineAccum;
use crate::backend::gpu::ops::moe::route::RouteOps;
use crate::backend::gpu::ops::moe::w4a8;
use crate::backend::gpu::ops::moe::w8a8;
use crate::generate::model::hc_pre_policy;
use crate::model_spec::{DeepseekV41Config, ModelSpec, RouterScore};

#[cfg(feature = "cuda")]
mod half_input;

mod dsa;
#[cfg(test)]
mod layer_certificate;

#[cfg(test)]
thread_local! {
    pub(in crate::backend::gpu::engine) static SUPPLY_CENSUS: std::cell::RefCell<Option<Vec<serde_json::Value>>> = const {
        std::cell::RefCell::new(None)
    };
}

#[cfg(test)]
pub(in crate::backend::gpu::engine) fn census_record(record: serde_json::Value) {
    SUPPLY_CENSUS.with(|records| {
        if let Some(records) = records.borrow_mut().as_mut() {
            records.push(record);
        }
    });
}
pub(crate) mod staged;

#[cfg(all(test, feature = "cuda"))]
pub(in crate::backend::gpu::engine) fn census_range(
    enabled: bool,
    position: usize,
    name: &str,
) -> (
    crate::backend::gpu::profile::Range,
    crate::backend::gpu::profile::Range,
    std::ffi::CString,
) {
    let message = std::ffi::CString::new(format!("D1 position={position} {name}")).unwrap();
    let enabled = enabled && [1, 63, 64, 127, 128, 129, 511, 512, 598].contains(&position);
    let window = crate::backend::gpu::profile::Range::new(
        enabled && (name == "graph-decode" || (name == "decode" && position != 1)),
        c"D1_CENSUS",
    );
    let range = crate::backend::gpu::profile::Range::new(enabled, &message);
    (range, window, message)
}

struct EngramWeights {
    projection: Fp8Projection,
    q: CudaSlice<bf16>,
    k: CudaSlice<bf16>,
}

struct EngramLayer {
    id: usize,
    records: CudaSlice<u8>,
    weights: Option<EngramWeights>,
    plans: Vec<(
        crate::backend::gpu::ops::linear::quantize::Fp8LookupProjection,
        crate::backend::gpu::ops::gated_residual::GatedResidualPlan,
    )>,
}

struct EngramMask {
    device: CudaSlice<u8>,
    host: Vec<u8>,
    known: usize,
}

impl EngramMask {
    fn new(s: &Arc<CudaStream>, rows: usize) -> Result<Self> {
        Ok(Self {
            device: s.alloc_zeros(rows)?,
            host: vec![0; rows],
            known: 0,
        })
    }

    fn update(&mut self, s: &Arc<CudaStream>, rows: usize, mask: Option<&[bool]>) -> Result<()> {
        let known = std::mem::take(&mut self.known);
        ensure!(
            rows > 0 && rows <= self.host.len() && mask.is_none_or(|m| m.len() == rows),
            "Engram mask extent"
        );
        let value = |i: usize| u8::from(mask.is_none_or(|m| m[i]));
        let changed = |i: &usize| *i >= known || self.host[*i] != value(*i);
        if let Some(start) = (0..rows).find(changed) {
            let end = (start + 1..rows).rfind(changed).unwrap_or(start) + 1;
            for (offset, byte) in self.host[start..end].iter_mut().enumerate() {
                *byte = value(start + offset);
            }
            s.memcpy_htod(
                &self.host[start..end],
                &mut self.device.slice_mut(start..end),
            )?;
        }
        self.known = known.max(rows);
        Ok(())
    }
}

pub(in crate::backend::gpu::engine) struct DeepseekEngram {
    pub(in crate::backend::gpu::engine) service: crate::models::engram::EngramService,
    layers: Vec<EngramLayer>,
    codes: CudaSlice<u8>,
    scales: CudaSlice<u8>,
    projection: CudaSlice<bf16>,
    output: CudaSlice<bf16>,
    gates: CudaSlice<f32>,
    mask: EngramMask,
    rows: usize,
    width: usize,
    hidden: usize,
    copies: usize,
    pub(in crate::backend::gpu::engine) prepared: Option<(usize, usize)>,
}

impl DeepseekEngram {
    pub(in crate::backend::gpu::engine) fn reset(&mut self) {
        self.service.reset();
        self.prepared = None;
        self.mask.known = 0;
    }

    fn load_weights(&mut self, loader: &mut crate::backend::gpu::weights::Loader) -> Result<()> {
        let n = (self.copies + 1) * self.hidden;
        let k = self.width * crate::models::engram::ENGRAM_HEAD_DIM;
        for layer in &mut self.layers {
            let p = format!("layers.{}.engram", layer.id);
            layer.weights = Some(EngramWeights {
                projection: Fp8Projection {
                    codes: loader.load_bytes(
                        &format!("{p}.wkv.weight"),
                        &[n, k],
                        safetensors::Dtype::F8_E4M3,
                    )?,
                    scale: loader.load_bytes(
                        &format!("{p}.wkv.scale"),
                        &[n / 32, k / 32],
                        safetensors::Dtype::F8_E8M0,
                    )?,
                },
                q: loader.load(&[(format!("{p}.q_weight"), vec![self.copies, self.hidden])])?,
                k: loader.load(&[(format!("{p}.k_weight"), vec![self.copies, self.hidden])])?,
            });
        }
        Ok(())
    }

    fn new(
        device: &Device,
        spec: &ModelSpec,
        manifest: &crate::format::checkpoint::TensorManifest,
        model: &Path,
        settings: &Settings,
        capacity: usize,
    ) -> Result<Self> {
        use crate::models::engram::ENGRAM_NATIVE_ROW_BYTES;
        use crate::models::engram::EngramHashSetup;
        use crate::models::engram::EngramService;
        let ds = spec
            .deepseek_v41
            .as_ref()
            .context("Engram model geometry missing")?;
        let setup = EngramHashSetup::derive(model)?;
        ensure!(
            setup.layer_ids == ds.engram_layer_ids
                && setup.layer_rows()? == ds.engram_num_embeddings
                && setup.ngram() == ds.engram_max_ngram_size as usize
                && setup.heads() == ds.engram_n_heads as usize
                && ds.engram_head_dim as usize == crate::models::engram::ENGRAM_HEAD_DIM,
            "Engram derived setup differs from model geometry"
        );
        let rows = settings.spec_budget.rows().min(capacity);
        let width = setup.hash_width();
        let available = crate::backend::setup::host_memory(Path::new("/"))? as usize;
        let budget = (available / 64).min(256 << 20);
        let request_bytes = rows * width * setup.layer_ids.len() * ENGRAM_NATIVE_ROW_BYTES * 3;
        let cache_rows = budget
            .checked_sub(request_bytes)
            .context("Engram host budget cannot hold prepared records")?
            / 512;
        ensure!(cache_rows > 0, "Engram LFU host budget admits zero rows");
        let layer_ids = setup.layer_ids.clone();
        let service = EngramService::open(model, manifest, setup, cache_rows, capacity)?;
        eprintln!(
            "{}",
            serde_json::json!({"deepseek_engram_setup": {
            "host_budget_bytes":budget,"cache_rows":cache_rows,"cache_charge_per_row":512,
            "request_bytes":request_bytes,"native_row_bytes":ENGRAM_NATIVE_ROW_BYTES,
            "lookup_columns":width,"layers":layer_ids,"io":"O_DIRECT"}})
        );
        let s = &device.stream;
        let hidden = spec.hidden as usize;
        let copies = ds.hc_mult as usize;
        Ok(Self {
            service,
            layers: layer_ids
                .iter()
                .map(|&id| {
                    Ok(EngramLayer {
                        id: id as usize,
                        records: s.alloc_zeros(rows * width * ENGRAM_NATIVE_ROW_BYTES)?,
                        weights: None,
                        plans: Vec::new(),
                    })
                })
                .collect::<Result<_>>()?,
            codes: s.alloc_zeros(rows * width * crate::models::engram::ENGRAM_HEAD_DIM)?,
            scales: s.alloc_zeros(rows * width * crate::models::engram::ENGRAM_SCALES)?,
            projection: s.alloc_zeros(rows * (copies + 1) * hidden)?,
            output: s.alloc_zeros(rows * copies * hidden)?,
            gates: s.alloc_zeros(rows * copies)?,
            mask: EngramMask::new(s, rows)?,
            rows,
            width,
            hidden,
            copies,
            prepared: None,
        })
    }

    fn bind(&mut self, device: &Device, hc: &HcRuntime, seq: SeqRef, epsilon: f32) -> Result<()> {
        self.mask.known = 0;
        use crate::backend::gpu::ops::gated_residual::GatedResidualPlan;
        use crate::backend::gpu::ops::gated_residual::GatedResidualViews;
        use crate::backend::gpu::ops::linear::quantize::Fp8LookupProjection;
        use crate::backend::gpu::ops::linear::quantize::Fp8LookupViews;
        let s = &device.stream;
        let k = self.width * crate::models::engram::ENGRAM_HEAD_DIM;
        let n = (self.copies + 1) * self.hidden;
        for layer in &mut self.layers {
            let w = layer
                .weights
                .as_ref()
                .context("Engram projection weights missing")?;
            for rows in 1..=self.rows {
                let r = rows as u32;
                let lookup = Fp8LookupProjection::new(
                    &device.ctx,
                    Fp8LookupViews {
                        records: view(
                            &layer.records,
                            s,
                            0,
                            [r, self.width as u32, 264],
                            [(self.width * 264) as u64, 264, 1],
                        )?,
                        codes: view(&self.codes, s, 0, [r, k as u32], [k as u64, 1])?,
                        scales: view(
                            &self.scales,
                            s,
                            0,
                            [r, (k / 32) as u32],
                            [(k / 32) as u64, 1],
                        )?,
                        sequence: seq,
                    },
                    view(
                        &w.projection.codes,
                        s,
                        0,
                        [n as u32, k as u32],
                        [k as u64, 1],
                    )?,
                    view(
                        &w.projection.scale,
                        s,
                        0,
                        [(n / 32) as u32, (k / 32) as u32],
                        [(k / 32) as u64, 1],
                    )?,
                    view(&self.projection, s, 0, [r, n as u32], [n as u64, 1])?,
                )?;
                let shape = [r, self.copies as u32, self.hidden as u32];
                let stride = [(self.copies * self.hidden) as u64, self.hidden as u64, 1];
                let gate = GatedResidualPlan::new(
                    &device.ctx,
                    GatedResidualViews {
                        input: view(&hc.stream, s, 0, shape, stride)?,
                        projection: view(&self.projection, s, 0, [r, n as u32], [n as u64, 1])?,
                        q_weight: view(
                            &w.q,
                            s,
                            0,
                            [self.copies as u32, self.hidden as u32],
                            [self.hidden as u64, 1],
                        )?,
                        k_weight: view(
                            &w.k,
                            s,
                            0,
                            [self.copies as u32, self.hidden as u32],
                            [self.hidden as u64, 1],
                        )?,
                        mask: view(&self.mask.device, s, 0, [r], [1])?,
                        output: view(&self.output, s, 0, shape, stride)?,
                        gates: view(
                            &self.gates,
                            s,
                            0,
                            [r, self.copies as u32],
                            [self.copies as u64, 1],
                        )?,
                        sequence: seq,
                    },
                    epsilon,
                    1e-6,
                )?;
                layer.plans.push((lookup, gate));
            }
        }
        Ok(())
    }

    fn prepare(
        &mut self,
        stream: &Arc<CudaStream>,
        ids: &[u32],
        position: usize,
        text_mask: Option<&[bool]>,
    ) -> Result<()> {
        self.prepared = None;
        let known_mask = std::mem::take(&mut self.mask.known);
        ensure!(
            !ids.is_empty() && ids.len() <= self.rows,
            "Engram request exceeds bound rows"
        );
        let (ticket, _) = self
            .service
            .prepare(ids, u32::try_from(position)?, text_mask)?;
        for layer in &mut self.layers {
            let native = ticket.take(layer.id as u32)?;
            stream.memcpy_htod(
                native.records,
                &mut layer.records.slice_mut(..native.records.len()),
            )?;
        }
        self.mask.known = known_mask;
        self.mask.update(stream, ids.len(), text_mask)?;
        self.prepared = Some((position, ids.len()));
        Ok(())
    }

    pub(in crate::backend::gpu::engine) fn run(
        &self,
        stream: &Arc<CudaStream>,
        layer_id: usize,
        rows: usize,
        hc: &mut HcRuntime,
    ) -> Result<()> {
        let Some(layer) = self.layers.iter().find(|v| v.id == layer_id) else {
            return Ok(());
        };
        let (lookup, gate) = layer
            .plans
            .get(rows.checked_sub(1).context("Engram has no rows")?)
            .context("Engram row count is not bound")?;
        lookup.run(stream)?;
        gate.run(stream)?;
        let elements = rows * self.copies * self.hidden;
        stream.memcpy_dtod(
            &self.output.slice(..elements),
            &mut hc.stream.slice_mut(..elements),
        )?;
        Ok(())
    }
}
pub fn deepseek_hc_binding(spec: &crate::model_spec::ModelSpec) -> Result<HcBinding> {
    let ds = spec
        .deepseek_v41
        .as_ref()
        .context("DeepSeek-V4.1 geometry missing")?;
    Ok(HcBinding {
        params: HcParams {
            mult: ds.hc_mult,
            hidden: spec.hidden,
            iters: ds.hc_sinkhorn_iters,
            eps: ds.hc_eps,
            norm_eps: spec.rms_eps,
        },
        policy: hc_pre_policy(spec.architecture)?,
        rounding: HcRounding::Fp32,
        // model.py Block.hc_post: out[m] = post[m]*x + sum_n comb[n,m]*residual[n]
        // (torch.sum over dim 2 after the [b,s,n,m,d] broadcast).
        orientation: HcCombOrientation::Transposed,
        fn_dtype: HcFnDtype::F32,
    })
}

mod ffn;
mod mixer;

pub(crate) use ffn::NormStep;
#[cfg(test)]
use ffn::RouteReadback;
#[cfg(feature = "cuda")]
use ffn::{BackboneHalfRms, half_last_logits, stage_backbone_rms_gain};
pub use ffn::{DeepseekFfn, FfnWeights, RoutedExpertWeights};
use ffn::{DeepseekFfnRun, FfnGeometry};
#[cfg(test)]
pub(crate) use ffn::{RecordedWindowReplay, WoBRow};
pub(crate) use mixer::MixerStep;
#[cfg(test)]
use mixer::rotary_inv_freq;
pub use mixer::{DeepseekMixer, Fp8Projection, MixerWeights};
use mixer::{MixerGeometry, weight_view};

impl Engine {
    #[cfg(feature = "cuda")]
    pub(in crate::backend::gpu::engine) fn capture_deepseek(&mut self) -> Result<()> {
        let rows = if self.spec.as_ref().is_some_and(|s| s.staged.is_some()) {
            4
        } else {
            1
        };
        for rows in 1..=rows {
            self.capture_deepseek_rows(rows)?;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(in crate::backend::gpu::engine) fn capture_deepseek_rows(
        &mut self,
        rows: usize,
    ) -> Result<()> {
        ensure!(!self.poisoned, "DeepSeek capture requires healthy state");
        ensure!(
            self.position < self.capacity,
            "DeepSeek capture exceeds capacity"
        );
        ensure!(
            self.spec.is_none() || self.spec.as_ref().is_some_and(|s| s.staged.is_some()),
            "DeepSeek graph draft is not bound"
        );
        let ffn = self
            .deepseek_ffn
            .as_ref()
            .context("DeepSeek graph FFN missing")?;
        ensure!(ffn.tiered, "DeepSeek graph tier binding missing");
        let bound = if rows == 1 {
            Some(&ffn.graphs)
        } else {
            ffn.verify_graphs.get(&rows)
        };
        if bound.is_some_and(|g| g.len() == self.config.num_hidden_layers) {
            return Ok(());
        }
        ensure!(
            bound.is_none_or(Vec::is_empty),
            "partial DeepSeek graph publication"
        );
        let mut graphs = Vec::with_capacity(self.config.num_hidden_layers);
        let result = (|| -> Result<()> {
            self.ensure_decode()?;
            self.prepare(rows)?;
            self.device.finish_upload()?;
            let before = self.device.ctx.mem_get_info()?.0;
            for layer in 0..self.config.num_hidden_layers {
                let prefix = crate::backend::gpu::engine::moe::graphs::record(self, |engine| {
                    engine.deepseek_graph_segment(layer, false, rows)
                })?;
                let suffix = crate::backend::gpu::engine::moe::graphs::record(self, |engine| {
                    engine.deepseek_graph_segment(layer, true, rows)
                })?;
                graphs.push((prefix, suffix));
            }
            let after = self.device.ctx.mem_get_info()?.0;
            eprintln!(
                "{}",
                serde_json::json!({"deepseek_graph_binding": {
                    "rows": rows, "segments": graphs.len() * 2,
                    "allocation_bytes": before.saturating_sub(after),
                    "free_before_bytes": before, "free_after_bytes": after,
                    "capacity_basis": "free memory after graph allocation"
                }})
            );
            Ok(())
        })();
        if let Err(error) = result {
            self.poisoned = true;
            return Err(error.context("DeepSeek graph capture transaction"));
        }
        let ffn = self
            .deepseek_ffn
            .as_mut()
            .context("DeepSeek graph FFN missing")?;
        if rows == 1 {
            ffn.graphs = graphs;
        } else {
            ffn.verify_graphs.insert(rows, graphs);
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn deepseek_graph_segment(&mut self, layer: usize, suffix: bool, rows: usize) -> Result<()> {
        use crate::generate::model::LayerProgram;
        use crate::generate::model::LayerStage;
        let step = crate::backend::Step {
            rows,
            input: if rows == 1 {
                crate::backend::Input::Token
            } else {
                crate::backend::Input::Ids
            },
            mask: crate::backend::Mask::Causal,
            head: if self.spec.as_ref().is_some_and(|s| s.staged.is_some()) {
                Head::All
            } else {
                Head::Last
            },
        };
        let LayerProgram::Hc(stages) =
            crate::generate::model::layer_program(&self.model_spec, layer)?
        else {
            anyhow::bail!("DeepSeek graph requires mHC layer program");
        };
        let split = stages
            .iter()
            .position(|stage| matches!(stage, LayerStage::Ffn))
            .context("DeepSeek graph layer program has no FFN")?;
        if suffix {
            self.deepseek_ffn
                .as_ref()
                .context("DeepSeek graph FFN missing")?
                .contribute::<false, false>(
                    &self.device.stream,
                    rows,
                    (&self.work.n, &mut self.work.out),
                    layer,
                    Accumulator::Fp32,
                    None,
                )?;
        } else {
            if layer == 0 {
                self.deepseek_embed(step)?;
            }
            self.capture_deepseek_input(layer, rows)?;
            if let Some(engram) = &self.deepseek_engram {
                engram.run(
                    &self.device.stream,
                    layer,
                    rows,
                    self.hc.as_mut().context("DeepSeek graph mHC missing")?,
                )?;
            }
        }
        for (index, stage) in stages.into_iter().enumerate() {
            if (suffix && index <= split) || (!suffix && index >= split) {
                continue;
            }
            self.run_layer_stage(index, stage, layer, step, &mut None)?;
        }
        #[cfg(test)]
        if suffix {
            self.check_capture_layer(layer)?;
        }
        if !suffix {
            self.deepseek_ffn
                .as_mut()
                .context("DeepSeek graph FFN missing")?
                .route_only(
                    &self.device.stream,
                    rows,
                    &self.work.n,
                    layer,
                    if step.head == Head::All { 1 } else { rows },
                )?;
        } else if layer + 1 == self.config.num_hidden_layers {
            self.deepseek_operator(crate::backend::Operator::Head, 0, step)?;
            if self.spec.is_none() {
                self.work.advance(&self.ops, &self.device.stream)?;
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(in crate::backend::gpu::engine) fn run_deepseek_graph(&mut self) -> Result<()> {
        self.run_deepseek_graph_rows(1)
    }

    #[cfg(feature = "cuda")]
    pub(in crate::backend::gpu::engine) fn run_deepseek_graph_rows(
        &mut self,
        rows: usize,
    ) -> Result<()> {
        ensure!(
            self.deepseek_engram
                .as_ref()
                .is_some_and(|e| e.prepared == Some((self.position, rows))),
            "DeepSeek graph Engram records are stale"
        );
        let ffn = self
            .deepseek_ffn
            .as_mut()
            .context("DeepSeek graph FFN missing")?;
        let slots = self
            .moe_slots
            .as_mut()
            .context("DeepSeek graph tier slots missing")?;
        let graphs = ffn.take_replay_graphs(rows, self.config.num_hidden_layers, || {
            if !slots.request_open {
                slots.begin_staging_request()?;
            }
            slots.begin_token()
        })?;
        let executed = (|| -> Result<()> {
            for (layer, (prefix, suffix)) in graphs.iter().enumerate() {
                #[cfg(test)]
                let prefix_range = census_range(
                    true,
                    self.position,
                    &format!("layer={layer} segment=prefix"),
                );
                prefix.launch()?;
                #[cfg(test)]
                drop(prefix_range);
                ffn.service_tier(&self.device.stream, rows, layer, slots)?;
                #[cfg(test)]
                let suffix_range = census_range(
                    true,
                    self.position,
                    &format!("layer={layer} segment=suffix"),
                );
                suffix.launch()?;
                #[cfg(test)]
                drop(suffix_range);
                slots.record_all_readers(&self.device.stream)?;
            }
            Ok(())
        })();
        let completed = slots.finish_token();
        if rows == 1 {
            ffn.graphs = graphs;
        } else {
            ffn.verify_graphs.insert(rows, graphs);
        }
        executed?;
        completed?;
        if let Some(rms) = ffn.half_rms.as_mut() {
            rms.check(&self.device.stream)?;
        }
        Ok(())
    }

    pub(in crate::backend::gpu::engine) fn capture_deepseek_input(
        &mut self,
        layer: usize,
        rows: usize,
    ) -> Result<()> {
        let Some(capture) = self.hidden_capture.as_mut() else {
            return Ok(());
        };
        let Some(slot) = capture.layer_slots[layer] else {
            return Ok(());
        };
        let s = &self.device.stream;
        self.hc
            .as_ref()
            .context("draft input mHC missing")?
            .mean(s, rows, &mut self.work.x)?;
        crate::backend::gpu::copy::columns(
            s,
            &self.work.x,
            &mut capture.values.slice_mut(..rows * capture.width),
            crate::backend::gpu::copy::Rect {
                rows,
                width: self.config.hidden_size,
                src_pitch: self.config.hidden_size,
                src_col: 0,
                dst_pitch: capture.width,
                dst_col: slot as usize * self.config.hidden_size,
            },
        )
    }

    fn deepseek_embed(&mut self, step: crate::backend::Step<'_>) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(rms) = self
            .deepseek_ffn
            .as_mut()
            .and_then(|ffn| ffn.half_rms.as_mut())
        {
            rms.clear_fault(&self.device.stream)?;
        }
        let ids = if matches!(step.input, crate::backend::Input::Token) {
            &self.work.token
        } else {
            &self.work.ids
        };
        self.hc
            .as_mut()
            .context("DeepSeek-V4.1 mHC runtime is not bound")?
            .begin_forward(
                &self.device.stream,
                step.rows,
                ids,
                self.weights
                    .embed
                    .as_ref()
                    .context("DeepSeek-V4.1 embedding missing")?,
            )
    }

    pub(in crate::backend::gpu::engine) fn prepare_deepseek_engram(
        &mut self,
        ids: &[u32],
        text_mask: Option<&[bool]>,
    ) -> Result<()> {
        if let Some(engram) = &mut self.deepseek_engram {
            engram.prepare(&self.device.stream, ids, self.position, text_mask)?;
            self.state.set_sequence(
                &self.device.stream,
                self.position as u32,
                ids.len() as u32,
                self.workspace_rows as u32,
            )?;
        }
        Ok(())
    }

    /// DeepSeek-V4.1 embedding, normalization and FP32 head dispatch.
    pub(in crate::backend::gpu::engine) fn deepseek_operator(
        &mut self,
        op: crate::backend::Operator,
        i: usize,
        step: crate::backend::Step<'_>,
    ) -> Result<()> {
        ensure!(
            !matches!(step.mask, crate::backend::Mask::Tree { .. }),
            "DeepSeek-V4.1 tree execution is not bound yet"
        );
        if matches!(op, crate::backend::Operator::Head) {
            #[cfg(feature = "cuda")]
            if let Some(rms) = self
                .deepseek_ffn
                .as_mut()
                .and_then(|ffn| ffn.half_rms.as_mut())
                && self.device.stream.capture_status()?
                    == cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
            {
                rms.check(&self.device.stream)?;
            }
            #[cfg(feature = "cuda")]
            if step.head == Head::All {
                return self.staged_head(step.rows);
            }
            ensure!(
                step.head != Head::All,
                "DeepSeek-V4.1 Head::All is not bound"
            );
            if step.head == Head::None {
                return Ok(());
            }
            ensure!(
                (1..=self.workspace_rows).contains(&step.rows),
                "DeepSeek-V4.1 Head rows outside workspace"
            );
            let h = self.config.hidden_size;
            let logits = self
                .logits_f32
                .as_mut()
                .context("FP32 head logits not bound")?;
            #[cfg(feature = "cuda")]
            let physical = self
                .deepseek_ffn
                .as_ref()
                .and_then(|ffn| ffn.half_rms.as_ref())
                .is_some_and(|rms| rms.ordinary_head);
            #[cfg(feature = "cuda")]
            if physical {
                half_last_logits(
                    &self.blas,
                    &self.device.stream,
                    (&self.work.n, &self.weights.head),
                    (step.rows, h, self.config.vocab_size),
                    logits,
                )?;
                self.ops
                    .argmax_f32(&self.device.stream, logits, &mut self.work.token)?;
                return Ok(());
            }
            let input = self.work.n.slice((step.rows - 1) * h..step.rows * h);
            self.ops
                .lm_head_f32(&self.device.stream, &input, &self.weights.head, logits)?;
            self.ops
                .argmax_f32(&self.device.stream, logits, &mut self.work.token)?;
            return Ok(());
        }
        if matches!(op, crate::backend::Operator::Embed) {
            if let Some(engram) = &self.deepseek_engram {
                ensure!(
                    engram.prepared == Some((self.position, step.rows)),
                    "Engram records were not prepared for this forward"
                );
            }
            return self.deepseek_embed(step);
        }
        if matches!(
            op,
            crate::backend::Operator::Norm | crate::backend::Operator::PostNorm
        ) {
            let Engine {
                deepseek_ffn,
                work,
                device,
                state,
                ..
            } = self;
            let ffn = deepseek_ffn
                .as_ref()
                .context("DeepSeek-V4.1 FFN runtime is not bound")?;
            let seq = state.seq_ref(&device.stream)?;
            let post = matches!(op, crate::backend::Operator::PostNorm);
            ffn.norm(
                &device.stream,
                NormStep {
                    seq,
                    rows: step.rows,
                    x: &work.x,
                    n: &mut work.n,
                    layer: i,
                    post,
                },
            )
            .with_context(|| {
                format!(
                    "DeepSeek-V4.1 layer {i} {}",
                    if post { "PostNorm" } else { "Norm" }
                )
            })?;
            return Ok(());
        }
        if matches!(op, crate::backend::Operator::NextNorm) {
            // The model-final norm runs once, after the last layer's HcPost:
            // the stream collapses with the last sublayer's own pre-mix
            // (model.py:1271), then one RMS with the global norm weight.
            // Earlier layers carry the stream unchanged.
            let last = self.config.num_hidden_layers - 1;
            if i != last {
                return Ok(());
            }
            let Engine {
                hc,
                deepseek_ffn,
                work,
                device,
                state,
                weights,
                ..
            } = self;
            let hc = hc
                .as_mut()
                .context("DeepSeek-V4.1 mHC runtime is not bound")?;
            hc.collapse_final(&device.stream, step.rows, &mut work.x)?;
            let ffn = deepseek_ffn
                .as_ref()
                .context("DeepSeek-V4.1 FFN runtime is not bound")?;
            let seq = state.seq_ref(&device.stream)?;
            let norm_weight = weights
                .norm
                .as_ref()
                .context("DeepSeek-V4.1 model-final norm weight missing")?;
            ffn.final_norm(
                &device.stream,
                seq,
                step.rows,
                &work.x,
                norm_weight,
                &mut work.n,
            )?;
            return Ok(());
        }
        anyhow::bail!("DeepSeek-V4.1 {op:?} execution is not bound yet (layer {i})")
    }

    /// DeepSeek-V4.1 FFN stage (stage 6 of the nine-stage program, model
    /// definition MoE.forward): the router, the routed W4A8 experts, the W8A8
    /// shared expert and the FP32 combine over the PostNorm rows, decode only.
    pub(in crate::backend::gpu::engine) fn deepseek_ffn_stage(
        &mut self,
        layer: usize,
        step: crate::backend::Step<'_>,
    ) -> Result<()> {
        ensure!(
            !matches!(step.mask, crate::backend::Mask::Tree { .. }),
            "DeepSeek-V4.1 tree execution is not bound yet"
        );
        #[cfg(feature = "cuda")]
        let staged = self.spec.as_ref().is_some_and(|spec| spec.staged.is_some());
        #[cfg(feature = "rocm")]
        let staged = false;
        let route_rows = if step.head == Head::All && staged {
            1
        } else {
            step.rows
        };
        let Engine {
            deepseek_ffn,
            moe_slots,
            work,
            device,
            ..
        } = self;
        let ffn = deepseek_ffn
            .as_mut()
            .context("DeepSeek-V4.1 FFN runtime is not bound")?;
        let tier = if ffn.tiered {
            Some(
                moe_slots
                    .as_mut()
                    .context("DeepSeek-V4.1 expert tier slots are not bound")?,
            )
        } else {
            None
        };
        ffn.run_with_tier(DeepseekFfnRun {
            prefill: step.input == crate::backend::Input::Ids && step.head != Head::All,
            s: &device.stream,
            rows: step.rows,
            route_rows,
            x: &work.n,
            out: &mut work.out,
            layer,
            accumulator: Accumulator::Fp32,
            tier,
            #[cfg(test)]
            fixed_routes: None,
        })
    }

    /// DeepSeek-V4.1 Mixer stage (stage 2 of the nine-stage program,
    /// model definition Block.forward): the attention sublayer over the
    /// latent window ring, decode rows only.
    pub(in crate::backend::gpu::engine) fn deepseek_mixer_stage(
        &mut self,
        layer: usize,
        step: crate::backend::Step<'_>,
    ) -> Result<()> {
        ensure!(
            !matches!(step.mask, crate::backend::Mask::Tree { .. }),
            "DeepSeek-V4.1 tree execution is not bound yet"
        );
        let position = self.position;
        let Engine {
            deepseek_mixer,
            blas,
            ops,
            work,
            device,
            state,
            ..
        } = self;
        let seq = state.seq_ref(&device.stream)?;
        let ring = state.latent_ring(layer)?;
        let mixer = deepseek_mixer
            .as_ref()
            .context("DeepSeek-V4.1 mixer runtime is not bound")?;
        mixer.run::<false>(
            &device.stream,
            blas,
            ops,
            ring,
            MixerStep {
                position,
                rows: step.rows,
                x: &work.n,
                qkv: &mut work.qkv,
                out: &mut work.out,
                seq,
                block: None,
            },
            layer,
        )
    }
}

/// Classification of one Text-scope manifest tensor under the dense load:
/// `Resident` uploads the published bytes; `Deferred` names a tensor no
/// bound runtime consumes (the four projection code/scale pairs are
/// resident through the native FP8 block-linear path).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum DenseLoad {
    Resident,
    Deferred,
}

/// `layers.{l}.ffn.experts.{e}.{role}` -> (layer, expert).
fn expert_index(name: &str) -> Option<(usize, usize)> {
    let mut parts = name.split('.');
    if parts.next()? != "layers" {
        return None;
    }
    let layer: usize = parts.next()?.parse().ok()?;
    if parts.next()? != "ffn" || parts.next()? != "experts" {
        return None;
    }
    let expert: usize = parts.next()?.parse().ok()?;
    Some((layer, expert))
}

/// Whole expert slots of `slot_bytes` admitted from `(free, total)` device bytes read after the
/// state is allocated: free less `total / 16`, the dense resident bytes, both workspaces, the DSA
/// scratch and a 512 MiB margin.
fn admitted_expert_slots(
    (free, total): (usize, usize),
    (dense, workspace, shared_prefill, scratch): (usize, usize, usize, usize),
    slot_bytes: usize,
) -> Result<usize> {
    ensure!(slot_bytes > 0, "DeepSeek-V4.1 expert slot holds no bytes");
    let held = (total / 16)
        .checked_add(dense)
        .and_then(|n| n.checked_add(workspace))
        .and_then(|n| n.checked_add(shared_prefill))
        .and_then(|n| n.checked_add(scratch))
        .and_then(|n| n.checked_add(512 * 1024 * 1024))
        .context("DeepSeek-V4.1 fixed residency overflow")?;
    let available = free.checked_sub(held).context(
        "DeepSeek-V4.1 dense resident weights/workspace exceed the device memory budget",
    )?;
    Ok(available / slot_bytes)
}

/// Dense-load class of one Text-scope tensor name (the audited names; the
/// mHC, projection, FFN-shared and router tensors are resident, and the
/// sparse-attention, engram, vision-token and per-expert tensors stay with
/// their unbound runtimes).
pub(crate) fn dense_load(name: &str) -> DenseLoad {
    if name.contains(".engram.embed.")
        || name.contains(".ffn.experts.")
        || name.ends_with("ffn.gate.bias_vl")
        || name.starts_with("image_")
    {
        return DenseLoad::Deferred;
    }
    DenseLoad::Resident
}

/// DeepSeek-V4.1 text engine with native expert staging.
/// Tiered CUDA decode captures two fixed regions per layer around host expert service.
impl Engine {
    pub(in crate::backend::gpu::engine) fn load_deepseek(
        dir: &Path,
        ordinal: usize,
        capacity: usize,
        requested_chunk: Option<usize>,
        settings: Settings,
        model_spec: crate::model_spec::ModelSpec,
        mode: SetupMode,
    ) -> Result<Self> {
        let runtime = settings
            .runtime_dir
            .clone()
            .context("DeepSeek-V4.1 setup requires Settings.runtime_dir")?;
        #[cfg(feature = "cuda")]
        let staged_depth = match mode {
            SetupMode::Mtp { verify_rows } => {
                ensure!(
                    (2..=4).contains(&verify_rows),
                    "D1 DSpark depth must be 1..=3"
                );
                Some(verify_rows - 1)
            }
            _ => None,
        };
        #[cfg(feature = "cuda")]
        let staged = staged_depth.is_some();
        #[cfg(feature = "rocm")]
        let _ = mode;
        let started = Instant::now();
        ensure!(
            (1..=model_spec.max_position as usize).contains(&capacity),
            "DeepSeek-V4.1 capacity outside 1..={}",
            model_spec.max_position
        );
        ensure!(
            settings.draft_model.is_none() && !settings.prefix_cache,
            "DeepSeek-V4.1 does not support draft or prefix-cache execution"
        );
        ensure!(
            settings.kv_format == crate::generate::kv::KvFormat::Bf16,
            "DeepSeek-V4.1 requires BF16 KV"
        );
        let ds = model_spec
            .deepseek_v41
            .as_ref()
            .context("DeepSeek-V4.1 geometry missing")?;
        let layers = ds.num_hidden_layers as usize;
        let workspace_rows = settings.spec_budget.rows().min(capacity);
        #[cfg(feature = "cuda")]
        ensure!(
            requested_chunk.is_none_or(|n| n == workspace_rows),
            "DeepSeek-V4.1 decode rows are {workspace_rows}; chunking is not bound"
        );
        let device = Device::new(ordinal)?;
        let s = &device.stream;
        let mapped = crate::format::checkpoint::MappedCheckpoint::open(dir)?;
        let manifest =
            mapped.manifest(&model_spec, crate::format::checkpoint::LoadPolicy::TextOnly)?;
        let mut engram =
            DeepseekEngram::new(&device, &model_spec, &manifest, dir, &settings, capacity)?;
        let expert_format = model_spec
            .expert_format
            .context("DeepSeek-V4.1 expert_format missing")?;
        let geometry = crate::experts::catalogue::ExpertGeometry::from_model(&model_spec)?;
        let catalogue = crate::experts::catalogue::ExpertCatalogue::from_manifest(
            &manifest,
            geometry,
            expert_format,
        )?;
        let slot_bytes = usize::try_from(catalogue.slot_bytes())
            .context("DeepSeek-V4.1 expert slot bytes overflow")?;
        // Resident-prefix admission from the free device memory: device
        // resident bytes (the dequantized projections hold two BF16 bytes per
        // published code) plus one layer's dequantization staging (freed
        // before the next layer), state, workspace and a fixed margin; the
        // remainder admits whole experts across the layers.
        let mut dense_bytes = 0usize;
        let mut planned_upload_bytes = 0usize;
        for (name, entry) in &manifest.entries {
            if !entry.load || entry.scope != crate::format::checkpoint::TensorScope::Text {
                continue;
            }
            match dense_load(name) {
                DenseLoad::Resident => {
                    dense_bytes = dense_bytes
                        .checked_add(entry.bytes)
                        .context("DeepSeek-V4.1 dense byte budget overflow")?;
                    planned_upload_bytes = planned_upload_bytes
                        .checked_add(entry.bytes)
                        .context("DeepSeek-V4.1 upload plan overflow")?;
                }
                DenseLoad::Deferred => {}
            }
        }
        let mut state =
            crate::backend::gpu::engine::mixer_state::StateStore::new(&model_spec, capacity, s)?;
        state.compressed = Some(
            crate::backend::gpu::engine::mixer_state::LatentCompressedState::new(
                &model_spec,
                capacity,
                workspace_rows,
                s,
            )?,
        );
        #[cfg(feature = "cuda")]
        if staged {
            state
                .compressed
                .as_mut()
                .context("D1 compression state missing")?
                .enable_prefixes(4, s)?;
        }

        let row_bytes = crate::plan::work_layout::RowWorkSpec::new(&model_spec)?.row_bytes()?;
        let dsa_shape = model_spec
            .deepseek_v41
            .as_ref()
            .context("DSA geometry missing")?
            .selection;
        let prefill_bytes = w8a8::SharedPrefillWorkspace::bytes(
            workspace_rows,
            model_spec.hidden as usize,
            model_spec
                .moe
                .as_ref()
                .context("shared expert geometry missing")?
                .shared_intermediate as usize,
        )?;
        let admitted_total = admitted_expert_slots(
            device.ctx.mem_get_info()?,
            (
                dense_bytes,
                workspace_rows
                    .checked_mul(row_bytes)
                    .context("DeepSeek-V4.1 workspace byte extent overflow")?,
                prefill_bytes,
                dsa::scratch_bytes(workspace_rows, capacity, &dsa_shape),
            ),
            slot_bytes,
        )?;
        #[cfg(test)]
        let full_residency_layer = match std::env::var("FF_DS41_FULL_RESIDENCY_LAYER") {
            Ok(value) => value
                .parse::<usize>()
                .context("FF_DS41_FULL_RESIDENCY_LAYER must be a layer index")?,
            Err(std::env::VarError::NotPresent) => usize::MAX,
            Err(error) => return Err(error.into()),
        };
        #[cfg(not(test))]
        let full_residency_layer = usize::MAX;
        let tiered = full_residency_layer == usize::MAX;
        if full_residency_layer != usize::MAX {
            ensure!(
                full_residency_layer < layers,
                "FF_DS41_FULL_RESIDENCY_LAYER {full_residency_layer} is outside the {layers} loaded layers"
            );
        }
        let full_residency = full_residency_layer != usize::MAX;
        let (resident_experts, rest) = if tiered {
            eprintln!(
                "{}",
                serde_json::json!({"deepseek_routed_residency": {
                    "mode": "capacity-derived host/disk tiers",
                    "slot_bytes": slot_bytes,
                    "dense_bytes": dense_bytes,
                    "tiered_service": "setup pending"
                }})
            );
            (0, 0)
        } else {
            let leftover = admitted_total.saturating_sub(geometry.experts as usize);
            let rest_prefix = if std::env::var_os("FF_DS41_LAYERS_LAYER").is_some() {
                1
            } else {
                (leftover / layers.max(1)).min(geometry.experts as usize)
            };
            ensure!(
                geometry.experts as usize + rest_prefix <= admitted_total,
                "layer-full residency does not fit: {admitted_total} admitted slots < {} experts + {rest_prefix}",
                geometry.experts
            );
            eprintln!(
                "{}",
                serde_json::json!({"deepseek_routed_residency": {
                    "mode": "layer-full gate scope",
                    "layer": full_residency_layer,
                    "single_layer_gate": std::env::var_os("FF_DS41_LAYERS_LAYER").is_some(),
                    "experts_per_layer": geometry.experts,
                    "rest_layers_prefix": rest_prefix,
                    "of": geometry.experts,
                    "slot_bytes": slot_bytes,
                    "dense_bytes": dense_bytes,
                    "tiered_service": "not bound; decode traps when routed outside the resident prefix"
                }})
            );
            (geometry.experts as usize, rest_prefix)
        };
        if !tiered {
            ensure!(
                resident_experts > 0,
                "DeepSeek-V4.1 routed-expert residency admits zero of the {} bytes/expert; the tiered expert service is not bound (dense resident bytes {dense_bytes})",
                slot_bytes
            );
        }
        let mix = MixerGeometry::new(&model_spec)?;
        let ffng = FfnGeometry::new(&model_spec)?;
        let (hidden, inter) = (ffng.hidden, ffng.expert_intermediate);
        let mut hc = HcRuntime::new(
            &device.ctx,
            s,
            deepseek_hc_binding(&model_spec)?,
            layers,
            workspace_rows,
        )?;
        let mut mixer = DeepseekMixer::new(&device.ctx, s, &model_spec, layers, workspace_rows)?;
        let mut ffn = DeepseekFfn::new(&device.ctx, s, &model_spec, layers, workspace_rows)?;
        // One closed-world pass: mHC and mixer weights bind as they load; the
        // FFN weights collect and bind after `checkpoint_mapped` returns (its
        // `finish_upload` orders the upload stream before the compute-stream
        // bias pull of `bind_layer`).
        struct DenseLoadOut {
            dsa: dsa::Weights,
            uploaded: usize,
            expert_uploads: usize,
            embed: CudaSlice<bf16>,
            head: CudaSlice<bf16>,
            norm: CudaSlice<bf16>,
            ffn: Vec<FfnWeights>,
            routed: Vec<Vec<RoutedExpertWeights>>,
        }
        #[cfg(feature = "cuda")]
        let ordinary_half_head = !staged && device.info.arch.fp16_stored_half();
        let dense = crate::backend::gpu::weights::checkpoint_mapped(
            &mapped,
            &device,
            Some(&manifest),
            false,
            |loader| {
                #[cfg(feature = "cuda")]
                if ordinary_half_head {
                    loader.select_fp16(&manifest, |e| e.layer.is_none() && e.role == "head.weight");
                }
                let mut ffn_layers = Vec::with_capacity(layers);
                engram.load_weights(loader)?;
                let dsa = dsa::load_weights(loader, &model_spec)?;
                for layer in 0..layers {
                    let p = format!("layers.{layer}");
                    let (a, f, m, w) = staged::load_layer(
                        loader,
                        &p,
                        &mix,
                        &ffng,
                        deepseek_hc_binding(&model_spec)?,
                    )?;
                    hc.bind_layer(layer, a, f)?;
                    mixer.bind_layer(layer, m)?;
                    ffn_layers.push(w);
                }
                let mut routed = Vec::with_capacity(layers);
                let mut expert_uploads = 0usize;
                for layer in 0..layers {
                    let layer_resident = if tiered {
                        0
                    } else if layer == full_residency_layer {
                        geometry.experts as usize
                    } else if full_residency {
                        rest
                    } else {
                        resident_experts
                    };
                    let p = format!("layers.{layer}.ffn.experts");
                    let mut slots = Vec::with_capacity(layer_resident);
                    for expert in 0..layer_resident {
                        let e = format!("{p}.{expert}");
                        slots.push(staged::routed(loader, &e, hidden, inter)?);
                        expert_uploads += 1;
                    }
                    routed.push(slots);
                }
                let h = model_spec.hidden as usize;
                let embed =
                    loader.load(&[("embed.weight".into(), vec![model_spec.vocab as usize, h])])?;
                let head =
                    loader.load(&[("head.weight".into(), vec![model_spec.vocab as usize, h])])?;
                let norm = loader.load(&[("norm.weight".into(), vec![h])])?;
                // Every Text tensor the load does not upload stays with its
                // unbound runtime; the manifest stays closed-world.
                for (name, entry) in &manifest.entries {
                    if entry.load && dense_load(name) == DenseLoad::Deferred {
                        if let Some((layer, expert)) = expert_index(name) {
                            let layer_resident = if layer == full_residency_layer {
                                geometry.experts as usize
                            } else if full_residency {
                                rest
                            } else {
                                resident_experts
                            };
                            if expert < layer_resident {
                                continue;
                            }
                        }
                        loader.defer(name)?;
                    }
                }
                Ok(DenseLoadOut {
                    dsa,
                    uploaded: loader.bytes,
                    expert_uploads,
                    embed,
                    head,
                    norm,
                    ffn: ffn_layers,
                    routed,
                })
            },
        )?
        .0;
        ensure!(
            dense.uploaded == planned_upload_bytes + dense.expert_uploads * slot_bytes,
            "DeepSeek-V4.1 uploaded {} bytes; the plan held {planned_upload_bytes} dense plus {} experts at {slot_bytes}",
            dense.uploaded,
            dense.expert_uploads
        );
        #[cfg(feature = "cuda")]
        let dense = if device.info.arch.fp16_stored_half() {
            let mut dense = dense;
            for (layer, w) in dense.ffn.iter_mut().enumerate() {
                stage_backbone_rms_gain(
                    &mapped,
                    &format!("layers.{layer}.attn_norm.weight"),
                    &mut w.norm,
                    s,
                )?;
                stage_backbone_rms_gain(
                    &mapped,
                    &format!("layers.{layer}.ffn_norm.weight"),
                    &mut w.post_norm,
                    s,
                )?;
            }
            stage_backbone_rms_gain(&mapped, "norm.weight", &mut dense.norm, s)?;
            ffn.half_rms = Some(BackboneHalfRms::new(&device.ctx, s, ordinary_half_head)?);
            dense
        } else {
            dense
        };
        for (layer, weights) in dense.ffn.into_iter().enumerate() {
            ffn.bind_layer(s, layer, weights)?;
        }
        #[cfg(feature = "cuda")]
        if device.info.arch.fp16_stored_half() {
            let mut cast = half_input::CheckedHalfInput::new(
                &device.ctx,
                s,
                workspace_rows
                    .checked_mul(hidden)
                    .context("router activation extent")?,
            )?;
            for (layer, bound) in ffn.layers.iter_mut().enumerate() {
                let bound = bound.as_mut().context("missing backbone router")?;
                cast.weight(
                    s,
                    &format!("layers.{layer}.ffn.gate.weight"),
                    &mut bound.weights.gate_weight,
                )?;
            }
            ffn.half_router = Some(cast);
        }
        for (layer, slots) in dense.routed.into_iter().enumerate() {
            for (expert, weights) in slots.into_iter().enumerate() {
                ffn.bind_routed(layer, expert, weights)?;
            }
        }
        if tiered {
            ffn.bind_tier(s)?;
        } else {
            ffn.finish_routed(s)?;
        }
        engram.bind(&device, &hc, state.seq_ref(s)?, model_spec.rms_eps)?;
        let ops = Ops::new_with_swiglu_rounding(&device.ctx, model_spec.swiglu_rounding())?;
        let closure = Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
            false,
            "DeepSeek-V4.1 fixed setup".into(),
        ));
        #[cfg(feature = "cuda")]
        let mut blas = Blas::new(&device, &ops, &runtime, closure.clone())?;
        #[cfg(feature = "rocm")]
        let mut blas = Blas::new(device.stream.clone())?;
        blas.enable_fp8(&device.ctx)?;
        ffn.prefill = ffn.prefill_plans(s, blas.fp8_ops()?, &ffn.shared_out, workspace_rows)?;
        #[cfg(feature = "cuda")]
        if ordinary_half_head {
            ensure!(
                !blas.bf16_row_family(),
                "DeepSeek head requires physical FP16 operands"
            );
            blas.prepare_wide_f32(1, model_spec.vocab as usize, hidden, false)?;
        }
        let mut work = Work::new(s, &model_spec, workspace_rows)?;
        mixer.dsa = Some(dsa::Runtime::new(
            (&device, &blas, &model_spec, &state, &mixer, &work),
            dense.dsa,
        )?);
        s.memcpy_htod(&[1i32], &mut work.length)?;
        let mut engine = Self {
            #[cfg(test)]
            capture_fail_after_layer: None,
            #[cfg(test)]
            capture_fail_stage: None,
            forward_rows: (1..=workspace_rows).collect(),
            graphs: Vec::new(),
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
            hidden_capture: None,
            hc: Some(hc),
            glm_dsa: None,
            deepseek_mixer: Some(mixer),
            deepseek_ffn: Some(ffn),
            deepseek_engram: Some(engram),
            qwen: None,
            recurrent: None,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            diffusion: None,
            moe: None,
            moe_slots: None,
            moe_prefill: None,
            native_route: None,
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
            weights: Weights {
                embed: Some(dense.embed),
                head: dense.head,
                norm: Some(dense.norm),
                layers: Vec::new(),
                bytes: dense.uploaded,
            },
            catalog: None,
            #[cfg(feature = "cuda")]
            dense_graphs: Vec::new(),
            state,
            capture_checkpoint: None,
            work,
            ops,
            blas,
            flash: None,
            decode: None,
            logits_f32: Some(s.alloc_zeros(model_spec.vocab as usize)?),
            qwen_device_prefix: false,
            device,
            config: model_spec.config(),
            model_spec,
            capacity,
            chunk: workspace_rows,
            workspace_rows,
            trace_layer: 0,
            position: 0,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            prefix_identity: None,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            prefix_identity_load_ms: 0.0,
            logits_cache: PrefixLogitsCache::default(),
            committed_prefix_ids: Vec::new(),
            pending_token: None,
            resident_ids_len: 0,
            last_input_kind: None,
            #[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
            diffusion_single_step: false,
            #[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
            diffusion_forced_draws: None,
        };
        #[cfg(feature = "cuda")]
        if staged {
            engine.attach_staged(dir, staged_depth.context("staged depth missing")?)?;
        }
        engine.closure.freeze_fixed()?;
        if tiered {
            #[cfg(feature = "cuda")]
            engine.capture_deepseek()?;
            #[cfg(feature = "cuda")]
            let (slots, admitted_rows) = if staged {
                if engine.spec_graph {
                    engine.capture_staged()?;
                }
                let [target, suffix] = crate::backend::gpu::engine::moe::Slots::load_joint(
                    &engine.device,
                    &engine.model_spec,
                    &manifest,
                    &engine
                        .spec
                        .as_ref()
                        .context("staged attachment missing")?
                        .draft
                        .config,
                    dir,
                    workspace_rows as u32,
                )?;
                engine
                    .spec
                    .as_mut()
                    .context("staged attachment missing")?
                    .draft
                    .bind_staged_slots(suffix)?;
                (target, workspace_rows as u32)
            } else {
                crate::backend::gpu::engine::moe::Slots::load_staging(
                    &engine.device,
                    &engine.model_spec,
                    &manifest,
                    dir,
                    workspace_rows as u32,
                    0,
                    None,
                )?
            };
            #[cfg(feature = "rocm")]
            let (slots, admitted_rows) = crate::backend::gpu::engine::moe::Slots::load_staging(
                &engine.device,
                &engine.model_spec,
                &manifest,
                dir,
                u32::try_from(workspace_rows)?,
                0,
                None,
            )?;
            engine.moe_slots = Some(slots);
            engine.chunk = admitted_rows as usize;
            engine.workspace_rows = admitted_rows as usize;
            engine.forward_rows = (1..=admitted_rows as usize).collect();
            engine.device.finish_upload()?;
        }
        ensure!(
            requested_chunk.is_none_or(|n| n == engine.chunk),
            "DeepSeek-V4.1 setup-derived row tile is {}; requested chunk differs",
            engine.chunk
        );
        eprintln!(
            "{}",
            serde_json::json!({"deepseek_row_capacity": {
                "allocated_rows": workspace_rows, "admitted_rows": engine.chunk,
                "work_bytes_per_row": row_bytes, "dense_bytes": dense_bytes,
                "state_bytes": engine.state.bytes(), "slot_bytes": slot_bytes,
                "top_k": geometry.top_k, "layers": geometry.layers
            }})
        );
        engine.reset()?;
        engine.closure.ready(started)?;
        Ok(engine)
    }
}

#[cfg(test)]
mod tests;
