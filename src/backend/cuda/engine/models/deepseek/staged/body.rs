use super::*;

pub(super) fn bf_trace(
    s: &Arc<CudaStream>,
    trace: &mut Option<&mut crate::format::trace::Trace>,
    name: &str,
    shape: Vec<usize>,
    data: &CudaSlice<bf16>,
) -> Result<()> {
    if let Some(t) = trace.as_deref_mut() {
        let count = shape.iter().product::<usize>();
        t.add(
            name.into(),
            shape,
            s.clone_dtoh(&data.slice(..count))?
                .into_iter()
                .map(bf16::to_f32)
                .collect(),
        )?;
    }
    Ok(())
}

pub(super) struct StagedHalfHead {
    pub(super) cast: CudaFunction,
    pub(super) shared_projection: CudaFunction,
    pub(super) projection_fault: crate::backend::cuda::ops::common::Fp16Fault,
    pub(super) input: CudaSlice<bf16>,
    pub(super) fault: CudaSlice<u32>,
}

impl StagedHalfHead {
    pub(super) fn convert(
        s: &Arc<CudaStream>,
        cast: &CudaFunction,
        fault: &mut CudaSlice<u32>,
        src: u64,
        dst: u64,
        count: usize,
    ) -> Result<()> {
        unsafe {
            s.launch_builder(cast)
                .arg(&src)
                .arg(&dst)
                .arg(&(count as u64))
                .arg(&0u32)
                .arg(fault)
                .launch(crate::backend::cuda::ops::common::grid(
                    count.div_ceil(256).min(65535),
                    256,
                ))?;
        }
        Ok(())
    }
    pub(super) fn weight(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        data: &mut CudaSlice<bf16>,
    ) -> Result<()> {
        use crate::backend::gpu::DevicePtrMut;
        let count = data.len();
        {
            let (ptr, _access) = data.device_ptr_mut(s);
            Self::convert(s, &self.cast, &mut self.fault, ptr, ptr, count)?;
        }
        ensure!(
            s.clone_dtoh(&self.fault)?[0] == 0,
            "{name} exceeds finite FP16 range"
        );
        Ok(())
    }
    pub(super) fn activation(
        &mut self,
        s: &Arc<CudaStream>,
        data: &CudaSlice<bf16>,
        count: usize,
    ) -> Result<()> {
        use crate::backend::gpu::DevicePtrMut;
        ensure!(
            count > 0 && count <= data.len() && count <= self.input.len(),
            "staged half activation extent"
        );
        let (src, _read) = data.device_ptr(s);
        let (dst, _write) = self.input.device_ptr_mut(s);
        Self::convert(s, &self.cast, &mut self.fault, src, dst, count)?;
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub(super) enum MarkovRows<'a> {
    Full(Option<&'a [u32]>),
    #[cfg(feature = "cuda")]
    Prefix(usize),
}
impl MarkovRows<'_> {
    pub(super) fn steps(
        self,
        block: usize,
        vocab: usize,
    ) -> Result<impl ExactSizeIterator<Item = (usize, Option<std::ops::Range<usize>>)>> {
        let full = matches!(self, Self::Full(_));
        Ok((0..self.count(block)?)
            .map(move |row| (row, full.then_some(row * vocab..(row + 1) * vocab))))
    }

    pub(super) fn count(self, block: usize) -> Result<usize> {
        match self {
            Self::Full(_) => Ok(block),
            #[cfg(feature = "cuda")]
            Self::Prefix(rows) => {
                ensure!(
                    (1..=3).contains(&rows) && rows <= block,
                    "invalid staged proposal depth {rows}"
                );
                Ok(rows)
            }
        }
    }
}

pub(super) fn check_shared_head_words(data: &[u8]) -> Result<()> {
    let (words, tail) = data.as_chunks::<2>();
    ensure!(
        tail.is_empty()
            && words
                .iter()
                .all(|w| u16::from_le_bytes(*w) & 0x7fff < 0x4780),
        "head.weight exceeds finite FP16 range"
    );
    Ok(())
}

pub(super) fn fp_trace(
    s: &Arc<CudaStream>,
    trace: &mut Option<&mut crate::format::trace::Trace>,
    name: &str,
    shape: Vec<usize>,
    data: &CudaSlice<f32>,
) -> Result<()> {
    if let Some(t) = trace.as_deref_mut() {
        let count = shape.iter().product::<usize>();
        t.add(name.into(), shape, s.clone_dtoh(&data.slice(..count))?)?;
    }
    Ok(())
}

impl StagedDraft {
    fn sequence(&self, rows: usize) -> Result<SeqRef> {
        ensure!(
            rows > 0 && rows <= self.rows && rows <= 64,
            "staged sequence row extent"
        );
        unsafe {
            self.stream
                .launch_builder(&self.prepare)
                .arg(&self.position)
                .arg(&self.sequence)
                .arg(&self.positions)
                .arg(&(rows as i32))
                .arg(&(self.capacity as i32))
                .arg(&0i32)
                .launch(crate::backend::cuda::ops::common::grid(1, 256))?;
        }
        Ok(SeqRef {
            ptr: self.sequence.device_ptr(&self.stream).0,
        })
    }

    pub(crate) fn inject(
        &mut self,
        input: &CudaSlice<bf16>,
        rows: usize,
        start: usize,
        position: Option<&CudaSlice<i32>>,
        compute: Compute<'_>,
        mut trace: Option<&mut crate::format::trace::Trace>,
    ) -> Result<()> {
        ensure!(
            rows > 0
                && rows <= self.rows
                && start
                    .checked_add(rows)
                    .is_some_and(|end| end <= self.capacity),
            "staged injection capacity"
        );
        let s = &self.stream;
        if let Some(position) = position {
            s.memcpy_dtod(position, &mut self.position)?;
        } else {
            s.memcpy_htod(&[start as i32], &mut self.position)?;
        }
        let seq = self.sequence(rows)?;
        let (h, capture) = (self.config.hidden_size, self.config.capture_width());
        ensure!(input.len() >= rows * capture, "staged tap extent");
        bf_trace(
            s,
            &mut trace,
            "input.main_hidden.0",
            vec![1, rows, capture],
            input,
        )?;
        self.mixer.ops.act_quant(
            s,
            view(
                input,
                s,
                0,
                [rows as u32, capture as u32],
                [capture as u64, 1],
            )?,
            &mut TensorMut(view(
                &self.main_codes,
                s,
                0,
                [rows as u32, capture as u32],
                [capture as u64, 1],
            )?),
            &mut TensorMut(view(
                &self.main_scales,
                s,
                0,
                [rows as u32, (capture / 32) as u32],
                [(capture / 32) as u64, 1],
            )?),
        )?;
        self.mixer.project::<true>(
            s,
            compute.blas,
            &self.main_projection,
            (
                view(
                    &self.main_codes,
                    s,
                    0,
                    [rows as u32, capture as u32],
                    [capture as u64, 1],
                )?,
                view(
                    &self.main_scales,
                    s,
                    0,
                    [rows as u32, (capture / 32) as u32],
                    [(capture / 32) as u64, 1],
                )?,
            ),
            TensorMut(view(
                &self.main,
                s,
                0,
                [rows as u32, h as u32],
                [h as u64, 1],
            )?),
        )?;
        bf_trace(s, &mut trace, "main_proj.0", vec![1, rows, h], &self.main)?;
        let main = view(
            &self.main,
            s,
            0,
            [rows as u32, 1, h as u32],
            [h as u64, h as u64, 1],
        )?;
        self.mixer.common.norm.rms_with(
            s,
            RowDomain {
                meta: seq,
                row_base: 0,
                row_capacity: rows as u32,
            },
            main,
            view(&self.main_norm, s, 0, [h as u32], [1])?,
            &mut TensorMut(main),
            RmsOptions {
                mode: RmsMode::Unrounded,
                eps: self.config.rms_norm_eps,
            },
        )?;
        bf_trace(s, &mut trace, "main_norm.0", vec![1, rows, h], &self.main)?;
        let codes = view(
            &self.mixer.act_hidden_codes,
            s,
            0,
            [rows as u32, h as u32],
            [h as u64, 1],
        )?;
        let groups = h / 32;
        let scales = view(
            &self.mixer.act_hidden_scales,
            s,
            0,
            [rows as u32, groups as u32],
            [groups as u64, 1],
        )?;
        self.mixer.ops.act_quant(
            s,
            view(&self.main, s, 0, [rows as u32, h as u32], [h as u64, 1])?,
            &mut TensorMut(codes),
            &mut TensorMut(scales),
        )?;
        for (stage, ring) in self.rings.iter().enumerate() {
            self.mixer.seed(
                s,
                &compute,
                (stage, ring),
                (codes, scales),
                &mut self.kv,
                seq,
            )?;
        }
        Ok(())
    }

    pub(crate) fn body(
        &mut self,
        start: usize,
        target: (&CudaSlice<bf16>, &CudaSlice<bf16>),
        compute: Compute<'_>,
        trace: Option<&mut crate::format::trace::Trace>,
        forced: Option<&[u32]>,
    ) -> Result<()> {
        let mut slots = self.slots.take();
        let result = self.body_tier(
            start,
            target,
            compute,
            trace,
            MarkovRows::Full(forced),
            slots.as_mut(),
        );
        self.slots = slots;
        result
    }

    pub(super) fn body_tier(
        &mut self,
        start: usize,
        target: (&CudaSlice<bf16>, &CudaSlice<bf16>),
        mut compute: Compute<'_>,
        mut trace: Option<&mut crate::format::trace::Trace>,
        selection: MarkovRows<'_>,
        mut tier: Option<&mut crate::backend::cuda::engine::moe::Slots>,
    ) -> Result<()> {
        let (b, h, v) = (
            self.config.block_size,
            self.config.hidden_size,
            self.config.vocab_size,
        );
        ensure!(
            start > 0 && start.checked_add(b).is_some_and(|end| end <= self.capacity),
            "staged proposal position"
        );
        ensure!(
            target.0.len() == v * h && target.1.len() == v * h,
            "staged shared embedding/head extent"
        );
        if let MarkovRows::Full(Some(ids)) = selection {
            ensure!(
                ids.len() == b && ids.iter().all(|id| (*id as usize) < v),
                "staged forced ids"
            );
        }
        ensure!(
            !self.ffn.tiered || tier.is_some(),
            "staged expert service is unbound"
        );
        for stage in 0..self.config.num_hidden_layers {
            self.prefix(stage, start, target.0, &mut compute, trace.as_deref_mut())?;
            if let Some(tier) = tier.as_deref_mut() {
                self.ffn.service_tier(&self.stream, b, stage, tier)?;
            }
            self.ffn.contribute::<true, false>(
                &self.stream,
                b,
                (&self.n, &mut self.out),
                stage,
                Accumulator::Fp32,
                tier.as_deref_mut(),
            )?;
            self.suffix(stage, trace.as_deref_mut())?;
        }
        self.heads(target.1, trace, selection)
    }

    pub(super) fn prefix(
        &mut self,
        stage: usize,
        start: usize,
        embedding: &CudaSlice<bf16>,
        compute: &mut Compute<'_>,
        mut trace: Option<&mut crate::format::trace::Trace>,
    ) -> Result<()> {
        let (b, h) = (self.config.block_size, self.config.hidden_size);
        let s = &self.stream;
        let seq = if stage == 0 {
            let seq = self.sequence(b)?;
            unsafe {
                s.launch_builder(&self.validate_anchor)
                    .arg(&mut self.ids)
                    .arg(&mut self.tokens)
                    .arg(&mut self.proposal_fault)
                    .arg(&(self.config.vocab_size as u32))
                    .launch(crate::backend::cuda::ops::common::grid(1, 1))?;
            }
            self.hc.begin_forward(s, b, &self.ids, embedding)?;
            if let Some(t) = trace.as_deref_mut() {
                t.add(
                    "input.anchor.0".into(),
                    vec![1],
                    s.clone_dtoh(&self.ids.slice(..1))?
                        .into_iter()
                        .map(|x| x as f32)
                        .collect(),
                )?;
            }
            seq
        } else {
            SeqRef {
                ptr: self.sequence.device_ptr(s).0,
            }
        };
        self.hc.hc_pre_blas(
            s,
            compute.blas,
            (stage, HcSublayer::Attention, HcPreSource::Carried),
            b,
            &mut self.x,
        )?;
        self.mix_trace(&mut trace, stage, "attn")?;
        bf_trace(
            s,
            &mut trace,
            &format!("stage{stage}.collapse.0"),
            vec![1, b, h],
            &self.x,
        )?;
        self.ffn.norm(
            s,
            NormStep {
                seq,
                rows: b,
                x: &self.x,
                n: &mut self.n,
                layer: stage,
                post: false,
            },
        )?;
        bf_trace(
            s,
            &mut trace,
            &format!("stage{stage}.attn_norm.0"),
            vec![1, b, h],
            &self.n,
        )?;
        #[cfg(test)]
        let query_capture = trace.is_some();
        #[cfg(test)]
        if query_capture {
            self.mixer
                .query_stores
                .borrow_mut()
                .insert("staged".into(), Vec::new());
        }
        self.mixer.run::<true>(
            s,
            compute.blas,
            compute.ops,
            &self.rings[stage],
            MixerStep {
                position: start,
                rows: b,
                x: &self.n,
                qkv: &mut self.qkv,
                out: &mut self.out,
                seq,
                block: Some(&mut self.block),
            },
            stage,
        )?;
        #[cfg(test)]
        if query_capture {
            let g = &self.mixer.geometry;
            let q = b * g.heads * g.head_dim;
            let mut stores = self.mixer.query_stores.borrow_mut();
            stores.remove("staged");
            stores.insert("q_rotary".into(), s.clone_dtoh(&self.qkv.slice(..q))?);
            stores.insert(
                "kv_rotary".into(),
                s.clone_dtoh(&self.qkv.slice(q..q + b * g.head_dim))?,
            );
            stores.insert("o_inverse".into(), s.clone_dtoh(&self.mixer.o.slice(..q))?);
            stores.insert(
                "wo_a".into(),
                s.clone_dtoh(&self.mixer.groups.slice(..b * g.o_groups * g.o_rank))?,
            );
            for name in [
                "q_a",
                "q_norm",
                "q_b",
                "kv_a",
                "kv_norm",
                "q_rotary",
                "kv_rotary",
                "o_inverse",
                "wo_a",
            ] {
                let values = stores
                    .remove(name)
                    .with_context(|| format!("staged attention primitive {name} missing"))?;
                stores.insert(format!("stage{stage}.{name}"), values);
            }
        }
        bf_trace(
            s,
            &mut trace,
            &format!("stage{stage}.attn.0"),
            vec![1, b, h],
            &self.out,
        )?;
        self.hc
            .hc_post(s, stage, HcSublayer::Attention, b, &self.out)?;
        self.hc.hc_pre_blas(
            s,
            compute.blas,
            (stage, HcSublayer::Ffn, HcPreSource::AttentionOwn),
            b,
            &mut self.x,
        )?;
        self.mix_trace(&mut trace, stage, "ffn")?;
        bf_trace(
            s,
            &mut trace,
            &format!("stage{stage}.collapse.1"),
            vec![1, b, h],
            &self.x,
        )?;
        self.ffn.norm(
            s,
            NormStep {
                seq,
                rows: b,
                x: &self.x,
                n: &mut self.n,
                layer: stage,
                post: true,
            },
        )?;
        bf_trace(
            s,
            &mut trace,
            &format!("stage{stage}.ffn_norm.0"),
            vec![1, b, h],
            &self.n,
        )?;
        let count = u32::try_from(b * h)?;
        unsafe {
            s.launch_builder(&self.router_cast)
                .arg(&self.n)
                .arg(&mut self.router_input)
                .arg(&count)
                .launch(crate::backend::cuda::ops::common::flat(b * h))?;
        }
        let experts = self.ffn.geometry.experts;
        compute.blas.linear_f32(
            view(
                &self.router_weights[stage],
                s,
                0,
                [experts as u32, h as u32],
                [h as u64, 1],
            )?,
            view(
                &self.router_input,
                s,
                0,
                [b as u32, h as u32],
                [h as u64, 1],
            )?,
            &mut TensorMut(view(
                &self.ffn.logits,
                s,
                0,
                [b as u32, experts as u32],
                [experts as u64, 1],
            )?),
        )?;
        self.ffn.select_only::<true>(s, b, stage)?;
        #[cfg(test)]
        self.ffn.set_projection_capture(s, trace.is_some())?;
        fp_trace(
            s,
            &mut trace,
            &format!("stage{stage}.route.0.0"),
            vec![b, self.ffn.geometry.top_k],
            &self.ffn.route_weights,
        )?;
        #[cfg(test)]
        fp_trace(
            s,
            &mut trace,
            &format!("stage{stage}.route_logits"),
            vec![b, self.ffn.geometry.experts],
            &self.ffn.logits,
        )?;
        if let Some(t) = trace {
            let ids = s.clone_dtoh(&self.ffn.ids.slice(..b * self.ffn.geometry.top_k))?;
            t.add(
                format!("stage{stage}.route.0.1"),
                vec![b, self.ffn.geometry.top_k],
                ids.into_iter().map(|v| v as f32).collect(),
            )?;
        }
        Ok(())
    }

    pub(super) fn suffix(
        &mut self,
        stage: usize,
        mut trace: Option<&mut crate::format::trace::Trace>,
    ) -> Result<()> {
        let (b, h) = (self.config.block_size, self.config.hidden_size);
        let s = &self.stream;
        #[cfg(test)]
        if let Some(t) = trace.as_deref_mut() {
            let g = &self.ffn.geometry;
            let routed = self
                .ffn
                .projected_routed
                .as_ref()
                .context("routed projection capture missing")?;
            let shared = self
                .ffn
                .projected_shared
                .as_ref()
                .context("shared projection capture missing")?;
            for (role, shape, data) in [
                ("routed", vec![b, g.top_k, 3, g.expert_intermediate], routed),
                ("shared", vec![b, 3, g.shared_intermediate], shared),
                (
                    "contributions",
                    vec![b, g.top_k, h],
                    &self.ffn.contributions,
                ),
                ("shared_out", vec![b, h], &self.ffn.shared_out),
            ] {
                let count = shape.iter().product::<usize>();
                t.add(
                    format!("stage{stage}.ffn_projections.{role}"),
                    shape,
                    s.clone_dtoh(&data.slice(..count))?
                        .into_iter()
                        .map(bf16::to_f32)
                        .collect(),
                )?;
            }
        }
        bf_trace(
            s,
            &mut trace,
            &format!("stage{stage}.ffn.0"),
            vec![1, b, h],
            &self.out,
        )?;
        self.hc.hc_post(s, stage, HcSublayer::Ffn, b, &self.out)?;
        bf_trace(
            s,
            &mut trace,
            &format!("stage{stage}.block.0.0"),
            vec![1, b, self.hc.binding.params.mult as usize, h],
            &self.hc.stream,
        )?;
        fp_trace(
            s,
            &mut trace,
            &format!("stage{stage}.block.0.1"),
            vec![1, b, self.hc.binding.params.mult as usize],
            &self.hc.mix_pre,
        )?;
        Ok(())
    }

    pub(super) fn heads(
        &mut self,
        head: &CudaSlice<bf16>,
        mut trace: Option<&mut crate::format::trace::Trace>,
        selection: MarkovRows<'_>,
    ) -> Result<()> {
        let (b, h, v, rank) = (
            self.config.block_size,
            self.config.hidden_size,
            self.config.vocab_size,
            self.config.markov_rank,
        );
        use crate::backend::gpu::DevicePtrMut;
        let steps = selection.steps(b, v)?;
        let count = steps.len();
        let s = &self.stream;
        let seq = SeqRef {
            ptr: self.sequence.device_ptr(s).0,
        };
        self.hc.collapse_final(s, b, &mut self.x)?;
        bf_trace(s, &mut trace, "stage2.collapse.2", vec![1, b, h], &self.x)?;
        self.ffn
            .final_norm(s, seq, b, &self.x, &self.final_norm, &mut self.n)?;
        bf_trace(s, &mut trace, "final_norm.0", vec![1, b, h], &self.n)?;
        let no_fault = crate::backend::cuda::ops::common::Fp16Fault::default();
        let (input, projection, projection_fault) = if let Some(half) = &mut self.half_head {
            s.memset_zeros(&mut half.fault)?;
            half.activation(s, &self.n, b * h)?;
            (&half.input, &half.shared_projection, &half.projection_fault)
        } else {
            (&self.n, &self.head_projection, &no_fault)
        };
        crate::backend::cuda::ops::common::run_fp16_fault(projection_fault, s, || {
            Bf16F32Plan::bind(
                projection.clone(),
                view(input, s, 0, [b as u32, h as u32], [h as u64, 1])?,
                view(head, s, 0, [v as u32, h as u32], [h as u64, 1])?,
                view(&self.base, s, 0, [b as u32, v as u32], [v as u64, 1])?,
            )?
            .run(s)
        })?;
        fp_trace(s, &mut trace, "base_head.0", vec![1, b, v], &self.base)?;
        for (row, score_span) in steps {
            unsafe {
                s.launch_builder(&self.parent_embedding)
                    .arg(&self.markov_embed)
                    .arg(&self.tokens.slice(row..row + 1))
                    .arg(&self.proposal_fault)
                    .arg(&mut self.parent)
                    .arg(&(rank as i32))
                    .launch(crate::backend::cuda::ops::common::flat(rank))?;
            }
            Bf16F32Plan::bind(
                self.head_projection.clone(),
                view(&self.parent, s, 0, [1, rank as u32], [rank as u64, 1])?,
                view(
                    &self.markov_head,
                    s,
                    0,
                    [v as u32, rank as u32],
                    [rank as u64, 1],
                )?,
                view(&self.bias, s, 0, [1, v as u32], [v as u64, 1])?,
            )?
            .run(s)?;
            fp_trace(
                s,
                &mut trace,
                &format!("markov.{row}.0"),
                vec![1, v],
                &self.bias,
            )?;
            if let Some(t) = trace.as_deref_mut() {
                let half = self.half_head.is_some();
                let values = s
                    .clone_dtoh(&self.parent)?
                    .into_iter()
                    .map(|v| {
                        if half {
                            half::f16::from_bits(v.to_bits()).to_f32()
                        } else {
                            v.to_f32()
                        }
                    })
                    .collect();
                t.add(format!("markov.{row}.1"), vec![1, rank], values)?;
            }
            let mut score_row = score_span.map(|span| self.scores.slice_mut(span));
            let score_ptr = score_row.as_mut().map(|dst| dst.device_ptr_mut(s));
            let scores = score_ptr.as_ref().map_or(0, |(ptr, _)| *ptr);
            unsafe {
                s.launch_builder(&self.sum)
                    .arg(&self.base.slice(row * v..(row + 1) * v))
                    .arg(&self.bias)
                    .arg(&scores)
                    .arg(&mut self.tokens.slice_mut(row + 1..row + 2))
                    .arg(&(v as i32))
                    .arg(&mut self.proposal_fault)
                    .arg(&(row as u32))
                    .launch(crate::backend::cuda::ops::common::grid(1, 1024))?;
            }
            if let MarkovRows::Full(Some(ids)) = selection {
                s.memcpy_htod(
                    &ids[row..row + 1],
                    &mut self.tokens.slice_mut(row + 1..row + 2),
                )?;
            }
        }
        let hidden = if let Some(half) = &mut self.half_head {
            half.activation(s, &self.x, count * h)?;
            &half.input
        } else {
            &self.x
        };
        unsafe {
            s.launch_builder(&self.confidence_dot)
                .arg(hidden)
                .arg(&self.markov_embed)
                .arg(&self.tokens.slice(..1))
                .arg(&self.tokens.slice(1..))
                .arg(&self.confidence)
                .arg(&mut self.confidences)
                .arg(&(count as i32))
                .arg(&(h as i32))
                .arg(&(rank as i32))
                .arg(&(v as i32))
                .arg(&self.proposal_fault)
                .launch(crate::backend::cuda::ops::common::grid(count, 256))?;
        }
        fp_trace(s, &mut trace, "confidence.0", vec![1, b], &self.confidences)?;
        fp_trace(s, &mut trace, "output.0.1", vec![1, b, v], &self.scores)?;
        fp_trace(s, &mut trace, "output.0.2", vec![1, b], &self.confidences)?;
        if let Some(t) = trace.as_deref_mut() {
            t.add(
                "output.0.0".into(),
                vec![1, b + 1],
                s.clone_dtoh(&self.tokens)?
                    .into_iter()
                    .map(|x| x as f32)
                    .collect(),
            )?;
        }
        self.cache_trace(&mut trace, "cache_after")?;
        Ok(())
    }

    fn mix_trace(
        &self,
        trace: &mut Option<&mut crate::format::trace::Trace>,
        stage: usize,
        role: &str,
    ) -> Result<()> {
        let (b, m) = (self.config.block_size, self.hc.binding.params.mult as usize);
        fp_trace(
            &self.stream,
            trace,
            &format!("stage{stage}.mix.{role}.0.0"),
            vec![1, b, m],
            &self.hc.mix_pre,
        )?;
        fp_trace(
            &self.stream,
            trace,
            &format!("stage{stage}.mix.{role}.0.1"),
            vec![1, b, m],
            &self.hc.mix_post,
        )?;
        fp_trace(
            &self.stream,
            trace,
            &format!("stage{stage}.mix.{role}.0.2"),
            vec![1, b, m, m],
            &self.hc.mix_comb,
        )
    }

    pub(crate) fn cache_trace(
        &self,
        trace: &mut Option<&mut crate::format::trace::Trace>,
        tag: &str,
    ) -> Result<()> {
        if let Some(t) = trace.as_deref_mut() {
            let g = &self.mixer.geometry;
            for (stage, ring) in self.rings.iter().enumerate() {
                let codes = self.stream.clone_dtoh(&ring.codes)?;
                let scales = self.stream.clone_dtoh(&ring.scales)?;
                ensure!(
                    scales.iter().all(|s| *s != 255),
                    "nonfinite canonical KV scale"
                );
                let values = codes
                    .iter()
                    .enumerate()
                    .map(|(i, code)| {
                        crate::numerics::fp8::decode_e4m3(*code)
                            * 2f32.powi(i32::from(scales[i / 32]) - 127)
                    })
                    .collect();
                t.add(
                    format!("stage{stage}.{tag}.0"),
                    vec![1, g.window, g.head_dim],
                    values,
                )?;
            }
        }
        Ok(())
    }
}
