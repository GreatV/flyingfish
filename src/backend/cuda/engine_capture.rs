use super::{Engine, engine_state::SpecPhase};
use crate::{
    backend::{Head, gpu::CudaGraph},
    trace::Trace,
};
use anyhow::{Context, Result, ensure};
#[cfg(feature = "cuda")]
use cudarc::driver::sys;

#[derive(Clone, Copy, Debug, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Graph {
    Decode,
    MoeRoute(usize),
    MoeContribute(usize),
    MoeJoin(usize),
    MoePeerTail(usize),
    Draft,
    Verify,
    TreeDraft,
    TreeVerify,
    TreeCommit,
    Inject(usize),
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CaptureFault {
    Begin,
    End,
    Instantiate,
}

impl Engine {
    pub(super) fn declare_graphs(&mut self) -> Result<()> {
        self.graphs = 'plans: {
            if self.model_spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
                break 'plans Vec::new();
            }
            if self.spec.as_ref().is_some_and(|spec| !spec.graph) {
                break 'plans Vec::new();
            }
            if self.model_spec.moe.is_some() {
                let widths = match &self.spec {
                    Some(spec) => crate::dspark::MIN_MOE_VERIFY_ROWS..=spec.max_verify_rows,
                    None => 1..=1,
                };
                let mut graphs: Vec<_> = if self
                    .moe_slots
                    .as_ref()
                    .context("MoE graph declaration has no slots")?
                    .all_resident()
                {
                    widths
                        .map(|_| {
                            if self.spec.is_some() {
                                Graph::Verify
                            } else {
                                Graph::Decode
                            }
                        })
                        .collect()
                } else {
                    let tail_start = self.moe_peer_tail_start()?;
                    let seg_end = tail_start.unwrap_or(self.model_spec.layers.len());
                    widths
                        .flat_map(|_| {
                            (0..seg_end)
                                .flat_map(|layer| {
                                    [
                                        Graph::MoeRoute(layer),
                                        Graph::MoeContribute(layer),
                                        Graph::MoeJoin(layer),
                                    ]
                                })
                                .chain(tail_start.map(Graph::MoePeerTail))
                        })
                        .collect()
                };
                if let Some(spec) = &self.spec {
                    graphs.push(Graph::Draft);
                    graphs.extend((1..=spec.inject_graphs.len()).map(Graph::Inject));
                }
                break 'plans graphs;
            }
            match &self.spec {
                None => vec![Graph::Decode],
                Some(spec) if !spec.graph => Vec::new(),
                Some(spec) => {
                    let mut graphs = if self.spec_budget.is_tree() {
                        vec![Graph::TreeDraft, Graph::TreeVerify, Graph::TreeCommit]
                    } else {
                        vec![Graph::Draft, Graph::Verify]
                    };
                    graphs.extend((1..=spec.inject_graphs.len()).map(Graph::Inject));
                    graphs
                }
            }
        };
        eprintln!(
            "{}",
            serde_json::json!({"backend_graph_declaration":self.graphs})
        );
        Ok(())
    }

    pub(super) fn has_graph(&self, graph: Graph) -> bool {
        if matches!(graph, Graph::Decode) {
            return self.graph.is_some() || self.dense_graph_ready();
        }
        if let Graph::MoeRoute(layer) | Graph::MoeContribute(layer) | Graph::MoeJoin(layer) = graph
        {
            let seg_end = self
                .moe_peer_tail_start()
                .ok()
                .flatten()
                .unwrap_or(self.model_spec.layers.len());
            return layer < seg_end && self.has_moe_segments();
        }
        #[cfg(feature = "cuda")]
        if let Graph::MoePeerTail(start) = graph {
            return self.moe_peer_tail_start().ok().flatten() == Some(start)
                && self.has_moe_peer_tail();
        }
        let Some(spec) = &self.spec else {
            return false;
        };
        match graph {
            Graph::Decode => self.graph.is_some(),
            Graph::MoeRoute(_)
            | Graph::MoeContribute(_)
            | Graph::MoeJoin(_)
            | Graph::MoePeerTail(_) => false,
            Graph::Draft => spec.draft_graph.is_some(),
            Graph::Verify => {
                if self.model_spec.moe.is_some() {
                    return self.has_moe_verify_graphs();
                }
                spec.verify_graph.is_some()
            }
            Graph::TreeDraft => spec.tree_draft_graph.is_some(),
            Graph::TreeVerify => spec.tree_verify_graph.is_some(),
            Graph::TreeCommit => spec.tree_commit_graph.is_some(),
            Graph::Inject(rows) => rows
                .checked_sub(1)
                .and_then(|r| spec.inject_graphs.get(r))
                .is_some_and(Option::is_some),
        }
    }

    pub(super) fn spec_verify_graph_ready(&self) -> bool {
        if self.has_moe_segments() {
            return true;
        }
        self.has_graph(Graph::Verify)
    }

    pub(super) fn check_graphs(&self) -> Result<()> {
        for &graph in &self.graphs {
            ensure!(
                self.has_graph(graph),
                "production Graph is missing: {graph:?}"
            );
        }
        Ok(())
    }

    pub fn check_ready(&self) -> Result<()> {
        ensure!(
            !self.poisoned,
            "engine state is poisoned; reset/reload is required"
        );
        self.closure.assert_ready()?;
        self.check_graphs()?;
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn check_capture_layer(&mut self, layer: usize) -> Result<()> {
        if let Some((fail_layer, remaining)) = &mut self.capture_fail_after_layer
            && *fail_layer == layer
        {
            *remaining = remaining
                .checked_sub(1)
                .context("invalid failure injection countdown")?;
            ensure!(
                *remaining != 0,
                "injected capture failure after layer {layer}"
            );
        }
        Ok(())
    }

    /// Graph capability of the bound execution path.
    pub fn graph_decode(&self) -> bool {
        if self.model_spec.architecture == crate::model_spec::Architecture::Glm5Next {
            #[cfg(feature = "cuda")]
            return self.moe_slots.is_some() && self.glm_graph_count() > 0;
            #[cfg(feature = "rocm")]
            return false;
        }
        if matches!(
            self.model_spec.architecture,
            crate::model_spec::Architecture::Clover
                | crate::model_spec::Architecture::DiffusionGemma
        ) {
            return false;
        }
        if let Some(ffn) = &self.deepseek_ffn {
            #[cfg(feature = "cuda")]
            return self.moe_slots.is_some() && ffn.graphs.len() == self.config.num_hidden_layers;
            #[cfg(feature = "rocm")]
            {
                let _ = ffn;
                return false;
            }
        }
        true
    }

    pub fn capture(&mut self) -> Result<()> {
        ensure!(
            !matches!(
                self.model_spec.architecture,
                crate::model_spec::Architecture::Clover
                    | crate::model_spec::Architecture::DiffusionGemma
            ),
            "canvas graph execution is not bound"
        );
        #[cfg(feature = "cuda")]
        if self.model_spec.architecture == crate::model_spec::Architecture::Glm5Next {
            return self.capture_glm();
        }
        ensure!(
            self.model_spec.architecture != crate::model_spec::Architecture::Glm5Next,
            "GLM storage-only expert graph segments are not bound"
        );
        #[cfg(feature = "cuda")]
        if self.deepseek_mixer.is_some() {
            return self.capture_deepseek();
        }
        ensure!(self.graph_decode(), "decode graph path is not bound");
        if self.moe.is_some() {
            return self.capture_moe();
        }
        if self.dense_streaming() {
            ensure!(
                self.spec.is_none(),
                "streamed dense decode graphs are not bound for draft-enabled engines"
            );
            return self.capture_dense_graph();
        }
        ensure!(
            self.spec.is_none(),
            "graph decode is not declared for draft-enabled engines"
        );
        if self.graph.is_some() {
            return Ok(());
        }
        self.closure.capture()?;
        #[cfg(feature = "cuda")]
        if let Some(chain) = self.mtp.as_mut() {
            chain.invalidate_verify();
        }
        self.ensure_decode()?;
        ensure!(
            self.position < self.capacity,
            "graph capture exceeds KV capacity"
        );
        ensure!(!self.poisoned, "capture requires healthy engine state");
        let s = self.device.stream.clone();
        let saved_position = s.clone_dtoh(&self.work.position)?;
        let saved_length = s.clone_dtoh(&self.work.length)?;
        let mut checkpoint = self
            .capture_checkpoint
            .take()
            .context("capture checkpoint missing")?;
        let result = (|| -> Result<CudaGraph> {
            checkpoint.save(&self.state, &self.work.token, self.position, &s, None)?;
            self.run_decode_step(None)?;
            s.synchronize()?;
            checkpoint.restore(&mut self.state, &mut self.work.token, &s)?;
            s.memcpy_htod(&saved_position, &mut self.work.position)?;
            s.memcpy_htod(&saved_length, &mut self.work.length)?;
            s.synchronize()?;
            #[cfg(test)]
            ensure!(
                self.capture_fail_stage != Some(CaptureFault::Begin),
                "injected capture begin failure"
            );
            #[cfg(feature = "cuda")]
            s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            #[cfg(feature = "rocm")]
            let capture = s.begin_capture()?;
            let launches = self.run_decode_step(None);
            // End capture even when a host-side launch check fails.
            #[cfg(feature = "cuda")]
            let captured = crate::backend::cuda::skinny_fault::end_capture(
                s.clone(),
                sys::CUgraphInstantiate_flags(0),
            );
            #[cfg(feature = "rocm")]
            let captured = capture.finish().map(Some);
            launches?;
            #[cfg(test)]
            ensure!(
                self.capture_fail_stage != Some(CaptureFault::End),
                "injected capture end failure"
            );
            let graph = captured?.context("empty decode graph")?;
            // end_capture also instantiates; the injection exercises disposal and rollback before publish.
            #[cfg(test)]
            ensure!(
                self.capture_fail_stage != Some(CaptureFault::Instantiate),
                "injected capture instantiate failure"
            );
            graph.upload()?;
            s.synchronize()?;
            Ok(graph)
        })();
        let restored = (|| -> Result<()> {
            checkpoint.restore(&mut self.state, &mut self.work.token, &s)?;
            s.memcpy_htod(&saved_position, &mut self.work.position)?;
            s.memcpy_htod(&saved_length, &mut self.work.length)?;
            s.synchronize()?;
            Ok(())
        })();
        self.capture_checkpoint = Some(checkpoint);
        if let Err(error) = restored {
            self.poisoned = true;
            return Err(error.context(format!(
                "capture state restore failed; capture error: {:?}",
                result.as_ref().err()
            )));
        }
        match result {
            Ok(graph) => self.graph = Some(graph),
            Err(error) => {
                self.poisoned = true;
                return Err(error.context("decode capture transaction failed"));
            }
        }
        Ok(())
    }
}

impl Engine {
    pub(super) fn ensure_tree_verify_graph(
        &mut self,
        step: crate::backend::Step<'_>,
    ) -> Result<()> {
        if self
            .spec
            .as_ref()
            .context("draft State is not enabled")?
            .tree_verify_graph
            .is_some()
        {
            return Ok(());
        }
        self.closure.capture()?;
        let s = self.device.stream.clone();
        let timer = std::time::Instant::now();
        let token = s.clone_dtoh(&self.work.token)?;
        let position = s.clone_dtoh(&self.work.position)?;
        let length = s.clone_dtoh(&self.work.length)?;
        self.run_step(step, None)?;
        s.synchronize()?;
        s.memcpy_htod(&token, &mut self.work.token)?;
        s.memcpy_htod(&position, &mut self.work.position)?;
        s.memcpy_htod(&length, &mut self.work.length)?;
        s.synchronize()?;
        #[cfg(feature = "cuda")]
        s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        #[cfg(feature = "rocm")]
        let capture = s.begin_capture()?;
        let launched = self.run_step(step, None);
        #[cfg(feature = "cuda")]
        let captured = crate::backend::cuda::skinny_fault::end_capture(
            s.clone(),
            sys::CUgraphInstantiate_flags(0),
        );
        #[cfg(feature = "rocm")]
        let captured = capture.finish().map(Some);
        launched?;
        let graph = captured?.context("empty tree verify Graph")?;
        graph.upload()?;
        s.synchronize()?;
        self.spec
            .as_mut()
            .context("draft State is not enabled")?
            .tree_verify_graph = Some(graph);
        eprintln!(
            "{}",
            serde_json::json!({"tree_graph_setup":{"phase":"verify","budget":self.spec_budget.rows(),"wall_ms":timer.elapsed().as_secs_f64()*1000.0}})
        );
        Ok(())
    }

    pub(super) fn tree_gather_scatter(&mut self) -> Result<()> {
        let spec = self.spec.as_mut().context("draft State is not enabled")?;
        let state = spec.tree.as_mut().context("tree State is not enabled")?;
        state.gather_path(
            &self.state.kv,
            &self
                .hidden_capture
                .as_ref()
                .context("target capture missing")?
                .values,
        )?;
        state.scatter(&mut self.state.kv)
    }

    pub(super) fn capture_tree_commit(&mut self) -> Result<()> {
        self.closure.capture()?;
        let s = self.device.stream.clone();
        s.synchronize()?;
        #[cfg(feature = "cuda")]
        s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        #[cfg(feature = "rocm")]
        let capture = s.begin_capture()?;
        let launched = self.tree_gather_scatter();
        #[cfg(feature = "cuda")]
        let captured = crate::backend::cuda::skinny_fault::end_capture(
            s.clone(),
            sys::CUgraphInstantiate_flags(0),
        );
        #[cfg(feature = "rocm")]
        let captured = capture.finish().map(Some);
        launched?;
        let graph = captured?.context("empty tree commit Graph")?;
        graph.upload()?;
        s.synchronize()?;
        self.spec
            .as_mut()
            .context("draft State is not enabled")?
            .tree_commit_graph = Some(graph);
        Ok(())
    }

    pub(super) fn tree_inject(&mut self, start: usize) -> Result<()> {
        let spec = self.spec.as_mut().context("draft State is not enabled")?;
        let state = spec.tree.as_ref().context("tree State is not enabled")?;
        spec.draft.inject_device(
            state.compact_hidden(),
            state.keep(),
            start,
            state.prefix(),
            super::super::draft::Compute {
                ops: &self.ops,
                blas: &mut self.blas,
            },
        )
    }

    pub(super) fn capture_tree_inject(&mut self, start: usize, rows: usize) -> Result<()> {
        if self
            .spec
            .as_ref()
            .context("draft State is not enabled")?
            .inject_graphs[rows - 1]
            .is_some()
        {
            return Ok(());
        }
        self.closure.capture()?;
        let s = self.device.stream.clone();
        self.tree_inject(start)?;
        s.synchronize()?;
        #[cfg(feature = "cuda")]
        s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        #[cfg(feature = "rocm")]
        let capture = s.begin_capture()?;
        let launched = self.tree_inject(start);
        #[cfg(feature = "cuda")]
        let captured = crate::backend::cuda::skinny_fault::end_capture(
            s.clone(),
            sys::CUgraphInstantiate_flags(0),
        );
        #[cfg(feature = "rocm")]
        let captured = capture.finish().map(Some);
        launched?;
        let graph = captured?.context("empty tree inject Graph")?;
        graph.upload()?;
        s.synchronize()?;
        self.spec
            .as_mut()
            .context("draft State is not enabled")?
            .inject_graphs[rows - 1] = Some(graph);
        Ok(())
    }

    pub(super) fn inject_capture(
        &mut self,
        rows: usize,
        start: usize,
        trace: Option<(&mut Trace, &str)>,
    ) -> Result<()> {
        let spec = self.spec.as_mut().context("draft state is not enabled")?;
        spec.draft.inject(
            &self
                .hidden_capture
                .as_ref()
                .context("target capture missing")?
                .values,
            rows,
            start,
            super::super::draft::Compute {
                ops: &self.ops,
                blas: &mut self.blas,
            },
            trace,
        )
    }

    pub(super) fn ensure_spec_graph(&mut self, phase: SpecPhase, start: usize) -> Result<()> {
        if self.model_spec.moe.is_some() && matches!(phase, SpecPhase::Verify(_)) {
            ensure!(
                self.has_moe_segments() || self.has_moe_verify_graphs(),
                "MoE verification graphs were not bound before Ready"
            );
            return Ok(());
        }
        let rows = phase.rows(self.spec.as_ref().context("draft is not enabled")?)?;
        if self
            .spec
            .as_mut()
            .context("draft is not enabled")?
            .graph_slot(phase)?
            .is_some()
        {
            return Ok(());
        }
        self.closure.capture()?;
        let timer = std::time::Instant::now();
        let s = self.device.stream.clone();
        let token = s.clone_dtoh(&self.work.token)?;
        let position = s.clone_dtoh(&self.work.position)?;
        let length = s.clone_dtoh(&self.work.length)?;
        if self.model_spec.moe.is_some() {
            self.spec
                .as_mut()
                .context("MoE draft missing")?
                .draft
                .checkpoint_kv(start)?;
        }
        let warmed = self.run_spec_device(phase, start);
        s.synchronize()?;
        if self.model_spec.moe.is_some() {
            self.spec
                .as_mut()
                .context("MoE draft missing")?
                .draft
                .restore_kv(start, 0)?;
        }
        s.memcpy_htod(&token, &mut self.work.token)?;
        s.memcpy_htod(&position, &mut self.work.position)?;
        s.memcpy_htod(&length, &mut self.work.length)?;
        s.synchronize()?;
        warmed?;
        #[cfg(feature = "cuda")]
        s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        #[cfg(feature = "rocm")]
        let capture = s.begin_capture()?;
        let launched = self.run_spec_device(phase, start);
        #[cfg(feature = "cuda")]
        let captured = crate::backend::cuda::skinny_fault::end_capture(
            s.clone(),
            sys::CUgraphInstantiate_flags(0),
        );
        #[cfg(feature = "rocm")]
        let captured = capture.finish().map(Some);
        launched?;
        let graph = captured?.context("empty spec Graph")?;
        graph.upload()?;
        s.synchronize()?;
        *self
            .spec
            .as_mut()
            .context("draft is not enabled")?
            .graph_slot(phase)? = Some(graph);
        eprintln!(
            "{}",
            serde_json::json!({"spec_graph_setup":{"phase":phase.name(),"rows":rows,"capacity":self.capacity,"wall_ms":timer.elapsed().as_secs_f64()*1000.0,"prefix":"device position","warmup":"selected implementation; token/position/length restored"}})
        );
        Ok(())
    }

    pub(super) fn launch_spec_graph(&mut self, phase: SpecPhase) -> Result<()> {
        if self.model_spec.moe.is_some()
            && let SpecPhase::Verify(rows) = phase
        {
            self.state.set_sequence(
                &self.device.stream,
                self.position as u32,
                rows as u32,
                self.workspace_rows as u32,
            )?;
            self.run_moe_graph(rows)?;
            self.spec.as_mut().context("MoE chain missing")?.active_rows = rows;
            return Ok(());
        }
        let spec = self.spec.as_mut().context("draft is not enabled")?;
        spec.graph_slot(phase)?
            .as_ref()
            .context("spec Graph has not been captured")?
            .launch()?;
        if let SpecPhase::Verify(rows) = phase {
            spec.active_rows = rows;
        }
        Ok(())
    }

    fn run_tree_draft_device(&mut self, start: usize) -> Result<()> {
        self.spec
            .as_mut()
            .context("draft is not enabled")?
            .draft
            .forward_base_device(
                &self.work.token,
                &self.work.position,
                start,
                (self.weights.embedding(), &self.weights.head),
                super::super::draft::Compute {
                    ops: &self.ops,
                    blas: &mut self.blas,
                },
            )
    }

    pub(super) fn ensure_tree_draft_graph(&mut self, start: usize) -> Result<()> {
        if self
            .spec
            .as_ref()
            .context("draft is not enabled")?
            .tree_draft_graph
            .is_some()
        {
            return Ok(());
        }
        self.closure.capture()?;
        let timer = std::time::Instant::now();
        let s = self.device.stream.clone();
        self.run_tree_draft_device(start)?;
        s.synchronize()?;
        #[cfg(feature = "cuda")]
        s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        #[cfg(feature = "rocm")]
        let capture = s.begin_capture()?;
        let launched = self.run_tree_draft_device(start);
        #[cfg(feature = "cuda")]
        let captured = crate::backend::cuda::skinny_fault::end_capture(
            s.clone(),
            sys::CUgraphInstantiate_flags(0),
        );
        #[cfg(feature = "rocm")]
        let captured = capture.finish().map(Some);
        launched?;
        let graph = captured?.context("empty tree draft Graph")?;
        graph.upload()?;
        s.synchronize()?;
        self.spec
            .as_mut()
            .context("draft is not enabled")?
            .tree_draft_graph = Some(graph);
        eprintln!(
            "{}",
            serde_json::json!({"tree_graph_setup":{"phase":"draft","rows":7,"capacity":self.capacity,"wall_ms":timer.elapsed().as_secs_f64()*1000.0}})
        );
        Ok(())
    }
}

impl Engine {
    pub(super) fn prepare_graphs(&mut self) -> Result<()> {
        self.set_token(0)?;
        if self.graphs.is_empty() {
            return Ok(());
        }
        if self.moe.is_some() {
            if self.spec.is_none() {
                return self.capture();
            }
            self.spec
                .as_mut()
                .context("MoE chain missing")?
                .draft
                .checkpoint_kv(0)?;
            self.ensure_spec_graph(SpecPhase::Draft, 0)?;
            self.launch_spec_graph(SpecPhase::Draft)?;
            self.device.stream.synchronize()?;
            self.spec
                .as_mut()
                .context("MoE chain missing")?
                .draft
                .restore_kv(0, 0)?;
            self.capture()?;
            let rows = self
                .spec
                .as_ref()
                .context("MoE chain missing")?
                .inject_graphs
                .len();
            for rows in 1..=rows {
                self.spec
                    .as_mut()
                    .context("MoE chain missing")?
                    .draft
                    .checkpoint_kv(0)?;
                self.ensure_spec_graph(SpecPhase::Inject(rows), 0)?;
                self.launch_spec_graph(SpecPhase::Inject(rows))?;
                self.device.stream.synchronize()?;
                self.spec
                    .as_mut()
                    .context("MoE chain missing")?
                    .draft
                    .restore_kv(0, 0)?;
            }
            self.spec.as_mut().context("MoE chain missing")?.active_rows = 0;
            return Ok(());
        }
        if self.spec.is_none() {
            self.capture()?;
            if let Some(graph) = &self.graph {
                graph.launch()?;
            } else {
                self.run_dense_graph()?;
            }
            self.device.stream.synchronize()?;
            self.check_logits()?;
            return Ok(());
        }
        let injections: Vec<_> = self
            .graphs
            .iter()
            .filter_map(|graph| match graph {
                Graph::Inject(rows) => Some(*rows),
                _ => None,
            })
            .collect();
        if !self.spec_budget.is_tree() {
            let verify_rows = self
                .spec
                .as_ref()
                .context("draft state missing")?
                .max_verify_rows;
            self.ensure_spec_graph(SpecPhase::Draft, 0)?;
            self.ensure_spec_graph(SpecPhase::Verify(verify_rows), 0)?;
            self.launch_spec_graph(SpecPhase::Draft)?;
            self.launch_spec_graph(SpecPhase::Verify(verify_rows))?;
            for rows in injections {
                self.ensure_spec_graph(SpecPhase::Inject(rows), 0)?;
                self.launch_spec_graph(SpecPhase::Inject(rows))?;
            }
        } else {
            self.ensure_tree_draft_graph(0)?;
            let count = self.spec_budget.rows();
            let tokens: Vec<_> = (0..count)
                .map(|r| if r < 8 { 0 } else { r as u32 })
                .collect();
            let parents: Vec<_> = (0..count)
                .map(|r| {
                    if r == 0 {
                        -1
                    } else if r < 8 {
                        (r - 1) as i32
                    } else {
                        0
                    }
                })
                .collect();
            let tree = crate::tree::Tree::edges(&tokens, &parents, 0, self.capacity)?;
            self.spec
                .as_mut()
                .context("draft state missing")?
                .tree
                .as_mut()
                .context("tree state missing")?
                .load(&tree)?;
            let positions: Vec<_> = tree.nodes().iter().map(|n| n.position).collect();
            let step = crate::backend::Step {
                rows: count,
                input: crate::backend::Input::Ids,
                head: Head::All,
                mask: crate::backend::Mask::Tree {
                    parents: &parents,
                    positions: &positions,
                },
            };
            self.ensure_tree_verify_graph(step)?;
            self.spec
                .as_ref()
                .context("draft state missing")?
                .tree_verify_graph
                .as_ref()
                .context("tree verify Graph missing")?
                .launch()?;
            let predictions = vec![0; count];
            for rows in injections {
                let plan = tree.select(&predictions, rows, &[])?;
                self.spec
                    .as_mut()
                    .context("draft state missing")?
                    .tree
                    .as_mut()
                    .context("tree state missing")?
                    .load_commit(&plan)?;
                self.tree_gather_scatter()?;
                if rows == 1 {
                    self.capture_tree_commit()?;
                }
                self.spec
                    .as_ref()
                    .context("draft state missing")?
                    .tree_commit_graph
                    .as_ref()
                    .context("tree commit Graph missing")?
                    .launch()?;
                self.capture_tree_inject(0, rows)?;
                self.spec
                    .as_ref()
                    .context("draft state missing")?
                    .inject_graphs[rows - 1]
                    .as_ref()
                    .context("tree inject Graph missing")?
                    .launch()?;
            }
            let spec = self.spec.as_mut().context("draft state missing")?;
            spec.tree_draft_graph
                .as_ref()
                .context("tree draft Graph missing")?
                .launch()?;
            for p in [1, 8, 64] {
                spec.draft.distributions_batch(&vec![(0, 0); p])?;
            }
        }
        self.device.stream.synchronize()?;
        Ok(())
    }

    pub(super) fn restore_setup(&mut self) -> Result<()> {
        let s = self.device.stream.clone();
        s.synchronize()?;
        let rows = if self.spec.is_some() {
            if self.spec_budget.is_tree() {
                self.spec_budget.rows()
            } else {
                self.spec
                    .as_ref()
                    .context("draft geometry missing")?
                    .draft
                    .config
                    .verify_rows()?
            }
        } else {
            1
        };
        for kv in &mut self.state.kv {
            for head in 0..self.config.num_key_value_heads {
                let lo = head * self.capacity * self.config.head_dim;
                let end = lo + rows * self.config.head_dim;
                s.memset_zeros(&mut kv.k.slice_mut(lo..end))?;
                s.memset_zeros(&mut kv.v.slice_mut(lo..end))?;
            }
        }
        for value in [
            &mut self.work.x,
            &mut self.work.n,
            &mut self.work.qkv,
            &mut self.work.attn,
            &mut self.work.out,
            &mut self.work.gu,
            &mut self.work.act,
            &mut self.work.logits,
        ] {
            s.memset_zeros(value)?;
        }
        s.memset_zeros(&mut self.work.ids)?;
        s.memset_zeros(&mut self.work.token)?;
        if let Some(capture) = &mut self.hidden_capture {
            s.memset_zeros(&mut capture.values)?;
        }
        if let Some(spec) = &mut self.spec {
            spec.draft.reset_setup()?;
            s.memset_zeros(&mut spec.logits)?;
            s.memset_zeros(&mut spec.predictions)?;
            spec.active_rows = 0;
            if let Some(tree) = &mut spec.tree {
                tree.reset_setup()?;
            }
        }
        self.reset()?;
        s.synchronize()?;
        ensure!(
            self.position == 0
                && self.token()? == 0
                && s.clone_dtoh(&self.work.position)? == [0]
                && s.clone_dtoh(&self.work.length)? == [1],
            "setup state was not restored"
        );
        Ok(())
    }
}
