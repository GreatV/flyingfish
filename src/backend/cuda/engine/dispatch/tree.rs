use super::*;

impl Engine {
    pub(in crate::backend::cuda::engine) fn ensure_verification(&mut self) -> Result<()> {
        let spec = self.spec.as_mut().context("draft state is not enabled")?;
        if self.deepseek_ffn.is_some() {
            ensure!(
                spec.draft.config.staged.is_some() && spec.checkpoint.is_some(),
                "native verification lacks staged transaction state"
            );
            return Ok(());
        }
        if self.qwen.is_some() {
            ensure!(
                spec.checkpoint.is_some() && spec.gdn_inputs.len() == self.state.gdn.len(),
                "MoE verification lacks transaction state or recurrent replay inputs"
            );
            return Ok(());
        }
        ensure!(
            !self.device.info.arch.fp16_stored_half(),
            "Turing target-chain verification requires matching physical FP16 QKV projection and RoPE KV cache writes"
        );
        if spec.verification.is_some() {
            return Ok(());
        }
        let rows = spec.draft.config.verify_rows()?;
        let attention = self.bind_chain_attention(rows)?;
        self.spec
            .as_mut()
            .context("draft state is not enabled")?
            .verification = Some(attention);
        Ok(())
    }

    pub(in crate::backend::cuda::engine) fn ensure_tree_attention(&mut self) -> Result<()> {
        ensure!(
            !self.device.info.arch.fp16_stored_half(),
            "Turing target-tree verification requires matching physical FP16 QKV projection and tree RoPE KV cache writes"
        );
        if self
            .spec
            .as_ref()
            .context("tree requires draft State")?
            .tree_attention
            .is_some()
        {
            return Ok(());
        }
        let rows = self.spec_budget.rows();
        let attention = self.bind_tree_attention(rows)?;
        let spec = self.spec.as_mut().context("tree requires draft State")?;
        spec.tree_attention = Some(attention);
        Ok(())
    }

    pub(in crate::backend::cuda::engine) fn invalidate_tree_verification(&mut self) {
        if let Some(state) = self.spec.as_mut().and_then(|spec| spec.tree.as_mut()) {
            state.verified = false;
        }
    }

    pub fn verify_tree(
        &mut self,
        tree: &crate::generate::tree::Tree,
        trace: Option<Target<'_>>,
    ) -> Result<Vec<u32>> {
        self.invalidate_tree_verification();
        ensure!(
            !self.poisoned,
            "tree transaction failed; reset/reload is required"
        );
        ensure!(
            tree.prefix() == self.position,
            "tree prefix does not match committed KV"
        );
        self.spec
            .as_mut()
            .context("tree verification requires draft State")?
            .tree
            .as_mut()
            .context("tree verification requires --spec-budget tree16/tree32/tree64")?
            .load(tree)?;
        let parents: Vec<_> = tree.nodes().iter().map(|n| n.parent).collect();
        let positions: Vec<_> = tree.nodes().iter().map(|n| n.position).collect();
        let step = crate::backend::Step {
            rows: tree.nodes().len(),
            input: crate::backend::Input::Ids,
            head: Head::All,
            mask: crate::backend::Mask::Tree {
                parents: &parents,
                positions: &positions,
            },
        };
        let graph = self
            .spec
            .as_ref()
            .context("draft State is not enabled")?
            .graph;
        ensure!(
            !graph || trace.is_none(),
            "tree Graph tracing requires --spec-graph false"
        );
        if graph {
            self.ensure_tree_verify_graph(step)?;
            let spec = self.spec.as_mut().context("draft State is not enabled")?;
            spec.tree_verify_graph
                .as_ref()
                .context("tree verify Graph is not captured")?
                .launch()?;
            spec.active_rows = tree.nodes().len();
        } else {
            self.run_step(step, trace)?;
        }
        let spec = self.spec.as_ref().context("draft State is not enabled")?;
        Self::check_tree_rope(spec)?;
        let values = self
            .device
            .stream
            .clone_dtoh(&spec.predictions.slice(..tree.nodes().len()))?;
        self.spec
            .as_mut()
            .and_then(|spec| spec.tree.as_mut())
            .context("tree state missing")?
            .verified = true;
        Ok(values)
    }

    pub fn tree_metadata(&self) -> Result<crate::backend::TreeMetadata> {
        let tree = self
            .spec
            .as_ref()
            .context("draft State is not enabled")?
            .tree
            .as_ref()
            .context("tree State is not enabled")?;
        let s = &self.device.stream;
        let n = tree.rows();
        Ok(crate::backend::TreeMetadata {
            ids: s.clone_dtoh(&tree.ids().slice(..n))?,
            ancestors: s.clone_dtoh(&tree.ancestors().slice(..n))?,
            positions: s.clone_dtoh(&tree.positions().slice(..n))?,
            slots: s.clone_dtoh(&tree.slots().slice(..n))?,
            valid_rows: s.clone_dtoh(tree.valid_rows())?[0],
            prefix: s.clone_dtoh(tree.prefix())?[0],
        })
    }

    pub fn tree_hidden(&self) -> Result<Vec<f32>> {
        let spec = self.spec.as_ref().context("draft State is not enabled")?;
        let rows = spec
            .tree
            .as_ref()
            .context("tree State is not enabled")?
            .rows();
        let capture = self
            .hidden_capture
            .as_ref()
            .context("target capture missing")?;
        Ok(self
            .device
            .stream
            .clone_dtoh(&capture.values.slice(..rows * capture.width))?
            .into_iter()
            .map(bf16::to_f32)
            .collect())
    }

    pub fn poison_tree_padding(&mut self, tree: &crate::generate::tree::Tree) -> Result<()> {
        let n = tree.nodes().len();
        let budget = self.spec_budget.rows();
        ensure!(
            self.spec_budget.is_tree() && n < budget && tree.prefix() + budget <= self.capacity,
            "padding negative control requires actual N<tree budget within capacity"
        );
        let d = self.config.head_dim;
        let values = vec![bf16::NAN; (budget - n) * d];
        for kv in &mut self.state.kv {
            for head in 0..self.config.num_key_value_heads {
                let lo = (head * self.capacity + tree.prefix() + n) * d;
                self.device
                    .stream
                    .memcpy_htod(&values, &mut kv.k.slice_mut(lo..lo + values.len()))?;
                self.device
                    .stream
                    .memcpy_htod(&values, &mut kv.v.slice_mut(lo..lo + values.len()))?;
            }
        }
        self.device.stream.synchronize()?;
        Ok(())
    }

    pub fn commit_tree(
        &mut self,
        tree: &crate::generate::tree::Tree,
        plan: &crate::generate::tree::Commit,
        eos: &[u32],
    ) -> Result<()> {
        let spec = self.spec.as_ref().context("draft State is not enabled")?;
        ensure!(
            tree.nodes().len() <= spec.predictions.len(),
            "tree prediction extent exceeds workspace"
        );
        let predictions = self
            .device
            .stream
            .clone_dtoh(&spec.predictions.slice(..tree.nodes().len()))?;
        self.commit_tree_checked(tree, plan, eos, &predictions)
    }

    pub fn commit_tree_fixture(
        &mut self,
        tree: &crate::generate::tree::Tree,
        plan: &crate::generate::tree::Commit,
        eos: &[u32],
        reference_predictions: &[u32],
    ) -> Result<()> {
        ensure!(
            reference_predictions.len() == tree.nodes().len()
                && reference_predictions
                    .iter()
                    .all(|&v| (v as usize) < self.config.vocab_size),
            "teacher-forced reference predictions have invalid extent/token"
        );
        self.commit_tree_checked(tree, plan, eos, reference_predictions)
    }

    pub(super) fn commit_tree_checked(
        &mut self,
        tree: &crate::generate::tree::Tree,
        plan: &crate::generate::tree::Commit,
        eos: &[u32],
        predictions: &[u32],
    ) -> Result<()> {
        ensure!(
            !self.poisoned,
            "tree transaction failed; reset/reload is required"
        );
        ensure!(
            self.spec
                .as_ref()
                .and_then(|spec| spec.tree.as_ref())
                .is_some_and(|state| state.verified_for(tree)),
            "commit requires the last successfully verified tree"
        );
        let mut cursor = crate::generate::tree::Cursor {
            position: self.position,
            token: self.token()?,
        };
        tree.check_commit(plan, predictions, eos, &cursor)?;
        self.invalidate_tree_verification();
        let result = (|| -> Result<()> {
            let spec = self.spec.as_mut().context("draft State is not enabled")?;
            spec.tree
                .as_mut()
                .context("tree State is not enabled")?
                .load_commit(plan)?;
            let graph = spec.graph;
            self.device.stream.synchronize()?;
            let s = self.device.stream.clone();
            let cached = graph
                && self
                    .spec
                    .as_ref()
                    .context("draft State is not enabled")?
                    .tree_commit_graph
                    .is_some();
            if cached {
                self.spec
                    .as_ref()
                    .context("draft State is not enabled")?
                    .tree_commit_graph
                    .as_ref()
                    .context("tree commit Graph missing")?
                    .launch()?;
            } else {
                self.tree_gather_scatter()?;
            }
            s.synchronize()?;
            if graph && !cached {
                self.capture_tree_commit()?;
            }
            if graph {
                self.capture_tree_inject(self.position, plan.rows.len())?;
            }
            if graph {
                self.spec
                    .as_ref()
                    .context("draft State is not enabled")?
                    .inject_graphs[plan.rows.len() - 1]
                    .as_ref()
                    .context("tree inject Graph missing")?
                    .launch()?;
            } else {
                self.tree_inject(self.position)?;
            }
            s.synchronize()?;
            let spec = self.spec.as_ref().context("draft State is not enabled")?;
            spec.tree
                .as_ref()
                .context("tree State is not enabled")?
                .select_logits(&spec.logits, &mut self.work.logits)?;
            s.memcpy_htod(&[plan.position as i32], &mut self.work.position)?;
            s.memcpy_htod(&[(plan.position + 1) as i32], &mut self.work.length)?;
            s.memcpy_htod(&[plan.next], &mut self.work.token)?;
            s.synchronize()?;
            self.logits_cache.mark_valid();
            tree.finish(plan, predictions, eos, &mut cursor)?;
            self.position = cursor.position;
            Ok(())
        })();
        if result.is_err() {
            self.poisoned = true;
        }
        result.context("tree commit failed; reset/reload required")
    }

    pub fn tree_kv_path(&self, path: &[usize]) -> Result<Vec<f32>> {
        let state = self
            .spec
            .as_ref()
            .context("draft State is not enabled")?
            .tree
            .as_ref()
            .context("tree State is not enabled")?;
        ensure!(
            !path.is_empty()
                && path[0] == 0
                && path.iter().all(|&i| i < state.rows())
                && path.windows(2).all(|r| r[0] < r[1]),
            "tree KV path is invalid"
        );
        let prefix = self.device.stream.clone_dtoh(state.prefix())?[0];
        ensure!(
            prefix >= 0 && prefix as usize == self.position,
            "tree KV path must be read before commit"
        );
        let mut result = Vec::new();
        let d = self.config.head_dim;
        for layer in &self.state.kv {
            for data in [&layer.k, &layer.v] {
                for head in 0..self.config.num_key_value_heads {
                    for &row in path {
                        let lo = (head * self.capacity + self.position + row) * d;
                        result.extend(
                            self.device
                                .stream
                                .clone_dtoh(&data.slice(lo..lo + d))?
                                .into_iter()
                                .map(bf16::to_f32),
                        );
                    }
                }
            }
        }
        Ok(result)
    }

    pub fn tree_injected_hidden(&self) -> Result<Vec<f32>> {
        let state = self
            .spec
            .as_ref()
            .context("draft State is not enabled")?
            .tree
            .as_ref()
            .context("tree State is not enabled")?;
        ensure!(
            state.keep() > 0,
            "tree injected hidden requires a committed path"
        );
        Ok(self
            .device
            .stream
            .clone_dtoh(
                &state
                    .compact_hidden()
                    .slice(..state.keep() * 5 * self.config.hidden_size),
            )?
            .into_iter()
            .map(bf16::to_f32)
            .collect())
    }
}
