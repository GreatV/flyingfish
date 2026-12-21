use super::ops::{add_round, dot_f32, normalize_row, softmax_bf16};
use super::{
    ForcedLogits, JointFixture, JointOps, JointPlan, JointRun, JointStages, JointWeights, WIDTH,
};
use crate::backend::gpu::{CudaSlice, CudaStream};
use anyhow::{Result, ensure};
use half::bf16;
use std::sync::Arc;

impl<'a> JointRun<'a> {
    pub(crate) fn new(
        stream: &'a Arc<CudaStream>,
        blas: &'a crate::backend::gpu::ops::blas::Blas,
        common: &'a crate::backend::gpu::ops::common::CommonOpsRef,
        ops: &'a JointOps,
        w: &'a JointWeights,
    ) -> Self {
        Self {
            stream,
            blas,
            common,
            ops,
            w,
        }
    }
}

impl JointRun<'_> {
    /// The staged head forward over the captured hidden rows: every frozen
    /// cell extent plus the disclosed end-to-end stages. `head_rows` is the
    /// output embedding `[vocab, 4096]`.
    pub fn forward(
        &self,
        plan: &mut JointPlan,
        fixture: &JointFixture,
        head_rows: &CudaSlice<bf16>,
        vocab: usize,
    ) -> Result<JointStages> {
        let seq = plan.seq;
        let nq = plan.questions;
        let no = plan.options;
        let w = &self.w;
        self.layer_norm(
            &plan.hidden_src,
            &mut plan.normed,
            seq,
            4096,
            &w.hidden_norm_w,
            &w.hidden_norm_b,
        )?;
        let hidden_norm_full: Vec<f32> = self
            .read(&plan.normed)?
            .iter()
            .map(|v| v.to_f32())
            .collect();
        self.gemm_rows(
            &w.memory_proj,
            0..WIDTH,
            &plan.normed,
            &mut plan.memory,
            seq,
            4096,
        )?;
        let memory_all = self.read(&plan.memory)?;
        self.stream.memcpy_dtod(
            &plan.normed.slice((seq - 1) * 4096..seq * 4096),
            &mut plan.global_row.slice_mut(..4096),
        )?;
        self.gemm_rows(
            &w.global_proj,
            0..WIDTH,
            &plan.global_row,
            &mut plan.small,
            1,
            4096,
        )?;
        let global: Vec<bf16> = self.read(&plan.small)?[..WIDTH].to_vec();

        let qspans: Vec<[i32; 2]> = fixture.questions.iter().map(|q| q.qspan).collect();
        let ospans: Vec<[i32; 2]> = fixture
            .questions
            .iter()
            .flat_map(|q| q.option_spans.iter().copied())
            .collect();
        self.upload_spans(&qspans, &mut plan.qbegins, &mut plan.qends)?;
        self.span_means(
            &plan.normed,
            &plan.qbegins,
            &plan.qends,
            &mut plan.qvecs,
            nq,
            4096,
        )?;
        self.upload_spans(&ospans, &mut plan.begins, &mut plan.ends)?;
        self.span_means(
            &plan.normed,
            &plan.begins,
            &plan.ends,
            &mut plan.ctx,
            no,
            4096,
        )?;
        let indices: Vec<i32> = ospans
            .iter()
            .flat_map(|s| {
                fixture.ids[s[0] as usize..s[1] as usize]
                    .iter()
                    .map(|&t| t as i32)
            })
            .collect();
        ensure!(indices.len() == plan.gather_rows, "lexical index extent");
        self.stream.memcpy_htod(&indices, &mut plan.lex_idx)?;
        self.row_gather(
            head_rows,
            &plan.lex_idx,
            &mut plan.gathered,
            plan.gather_rows,
            vocab,
            4096,
        )?;
        let mut bounds: Vec<[i32; 2]> = Vec::with_capacity(no);
        let mut offset = 0i32;
        for s in &ospans {
            bounds.push([offset, offset + (s[1] - s[0])]);
            offset += s[1] - s[0];
        }
        self.upload_spans(&bounds, &mut plan.begins, &mut plan.ends)?;
        self.span_means(
            &plan.gathered,
            &plan.begins,
            &plan.ends,
            &mut plan.lex,
            no,
            4096,
        )?;

        self.gemm_rows(
            &w.option_context_proj,
            0..WIDTH,
            &plan.ctx,
            &mut plan.small,
            no,
            4096,
        )?;
        let ctx_proj = self.read(&plan.small)?;
        self.gemm_rows(
            &w.option_lexical_proj,
            0..WIDTH,
            &plan.lex,
            &mut plan.small2,
            no,
            4096,
        )?;
        let lex_proj = self.read(&plan.small2)?;
        self.gemm_rows(
            &w.option_question_proj,
            0..WIDTH,
            &plan.qvecs,
            &mut plan.oq,
            nq,
            4096,
        )?;
        let oq_proj = self.read(&plan.oq)?;
        self.gemm_rows(
            &w.question_proj,
            0..WIDTH,
            &plan.qvecs,
            &mut plan.scorer_h,
            nq,
            4096,
        )?;
        let base_fields = self.read(&plan.scorer_h)?;

        let mut option_queries = Vec::with_capacity(no * WIDTH);
        let mut q_base = 0usize;
        for (qi, q) in fixture.questions.iter().enumerate() {
            let count = q.option_spans.len();
            for oi in 0..count {
                let i = q_base + oi;
                let t = add_round(
                    &ctx_proj[i * WIDTH..(i + 1) * WIDTH],
                    &lex_proj[i * WIDTH..(i + 1) * WIDTH],
                )?;
                let row = add_round(&t, &oq_proj[qi * WIDTH..(qi + 1) * WIDTH])?;
                option_queries.extend_from_slice(&row);
            }
            q_base += count;
        }
        self.upload(&option_queries, &mut plan.routing[0])?;

        self.routing_layer(plan, 0, 0)?;
        let routing0: Vec<f32> = self
            .read(&plan.routing[1])?
            .iter()
            .map(|v| v.to_f32())
            .collect();
        self.routing_layer(plan, 1, 1)?;
        let routed = self.read(&plan.routing[0])?;
        let routing1: Vec<f32> = routed.iter().map(|v| v.to_f32()).collect();

        let mut summaries: Vec<bf16> = Vec::with_capacity(nq * WIDTH);
        let mut q_base = 0usize;
        for (qi, q) in fixture.questions.iter().enumerate() {
            let count = q.option_spans.len();
            let field = &base_fields[qi * WIDTH..(qi + 1) * WIDTH];
            let scores: Vec<bf16> = (q_base..q_base + count)
                .map(|i| {
                    let dot = bf16::from_f32(dot_f32(&routed[i * WIDTH..(i + 1) * WIDTH], field)?);
                    Ok(bf16::from_f32(dot.to_f32() / (WIDTH as f32).sqrt()))
                })
                .collect::<Result<Vec<_>>>()?;
            let weights = softmax_bf16(&scores);
            let mut acc = vec![0f32; WIDTH];
            for (wi, w) in weights.iter().enumerate() {
                let row = &routed[(q_base + wi) * WIDTH..(q_base + wi + 1) * WIDTH];
                for c in 0..WIDTH {
                    let product = bf16::from_f32(w.to_f32() * row[c].to_f32());
                    acc[c] += product.to_f32();
                }
            }
            summaries.extend(acc.iter().map(|v| bf16::from_f32(*v)));
            q_base += count;
        }
        self.upload(&summaries, &mut plan.small)?;
        self.layer_norm(
            &plan.small,
            &mut plan.small2,
            nq,
            WIDTH,
            &w.option_summary_norm_w,
            &w.option_summary_norm_b,
        )?;
        let normed_summaries = self.read(&plan.small2)?;
        let type_embedding = self.read(&w.type_embedding)?;
        let mut fields_host: Vec<bf16> = Vec::with_capacity(nq * WIDTH);
        for qi in 0..nq {
            let t = add_round(
                &base_fields[qi * WIDTH..(qi + 1) * WIDTH],
                &normed_summaries[qi * WIDTH..(qi + 1) * WIDTH],
            )?;
            let t = add_round(&t, &global)?;
            let row = add_round(
                &t,
                &type_embedding[fixture.questions[qi].type_id as usize * WIDTH
                    ..(fixture.questions[qi].type_id as usize + 1) * WIDTH],
            )?;
            fields_host.extend_from_slice(&row);
        }
        self.upload(&fields_host, &mut plan.fields)?;

        let mut decoder: [Vec<f32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for (layer, cell) in decoder.iter_mut().enumerate() {
            self.decoder_layer(plan, layer)?;
            *cell = self
                .read(&plan.fields)?
                .iter()
                .map(|v| v.to_f32())
                .collect();
        }
        self.layer_norm(
            &plan.fields,
            &mut plan.small,
            nq,
            WIDTH,
            &w.field_norm_w,
            &w.field_norm_b,
        )?;
        let fields_all = self.read(&plan.small)?;
        let logits = self.score_options(plan, fixture)?;

        let count_last = fixture.questions[nq - 1].option_spans.len();
        Ok(JointStages {
            memory_row0: memory_all[..WIDTH].iter().map(|v| v.to_f32()).collect(),
            question_proj_row0: base_fields[..WIDTH].iter().map(|v| v.to_f32()).collect(),
            option_question_last_row0: oq_proj[(nq - 1) * WIDTH..nq * WIDTH]
                .iter()
                .map(|v| v.to_f32())
                .collect(),
            option_context_last_row0: ctx_proj
                [(no - count_last) * WIDTH..(no - count_last + 1) * WIDTH]
                .iter()
                .map(|v| v.to_f32())
                .collect(),
            option_lexical_last_row0: lex_proj
                [(no - count_last) * WIDTH..(no - count_last + 1) * WIDTH]
                .iter()
                .map(|v| v.to_f32())
                .collect(),
            global: global.iter().map(|v| v.to_f32()).collect(),
            routing: [routing0, routing1],
            decoder,
            fields_row0: fields_all[..WIDTH].iter().map(|v| v.to_f32()).collect(),
            logits,
            hidden_norm_full,
        })
    }

    /// The hidden_norm stage on caller rows (forced common-input cell).
    pub fn hidden_norm(&self, plan: &mut JointPlan, rows: &[bf16]) -> Result<Vec<f32>> {
        ensure!(rows.len() == plan.seq * 4096, "hidden_norm extent");
        self.upload(rows, &mut plan.hidden_src)?;
        self.layer_norm(
            &plan.hidden_src,
            &mut plan.normed,
            plan.seq,
            4096,
            &self.w.hidden_norm_w,
            &self.w.hidden_norm_b,
        )?;
        Ok(self
            .read(&plan.normed)?
            .iter()
            .map(|v| v.to_f32())
            .collect())
    }

    /// The routing pair on caller-supplied rows (forced common-input cells):
    /// both layers over the raw projected memory.
    pub fn forced_routing(
        &self,
        plan: &mut JointPlan,
        queries: &[bf16],
        memory: &[bf16],
    ) -> Result<[Vec<f32>; 2]> {
        ensure!(
            queries.len() == plan.options * WIDTH && memory.len() == plan.seq * WIDTH,
            "forced routing extent"
        );
        self.upload(memory, &mut plan.memory)?;
        self.upload(queries, &mut plan.routing[0])?;
        self.routing_layer(plan, 0, 0)?;
        let r0: Vec<f32> = self
            .read(&plan.routing[1])?
            .iter()
            .map(|v| v.to_f32())
            .collect();
        self.routing_layer(plan, 1, 1)?;
        let r1: Vec<f32> = self
            .read(&plan.routing[0])?
            .iter()
            .map(|v| v.to_f32())
            .collect();
        Ok([r0, r1])
    }

    /// The scoring epilogue from the final fields and routed options in
    /// `plan.small` / `plan.routing[0]` with the fixture's question layout:
    /// option_norm, anchors, priors, cosines, features, residual scorer and
    /// the per-question logits.
    fn score_options(&self, plan: &mut JointPlan, fixture: &JointFixture) -> Result<Vec<Vec<f32>>> {
        let nq = plan.questions;
        let no = plan.options;
        let w = &self.w;
        let fields_all = self.read(&plan.small)?;
        self.layer_norm(
            &plan.routing[0],
            &mut plan.small2,
            no,
            WIDTH,
            &w.option_norm_w,
            &w.option_norm_b,
        )?;
        let options_normed = self.read(&plan.small2)?;

        let qvecs = self.read(&plan.qvecs)?;
        let global_hidden: Vec<bf16> = self.read(&plan.global_row)?;
        let lexical_all = self.read(&plan.lex)?;

        let mut features: Vec<bf16> = Vec::with_capacity(no * 4 * WIDTH);
        let mut priors: Vec<bf16> = Vec::with_capacity(no);
        let mut cosines: Vec<bf16> = Vec::with_capacity(no);
        let mut q_base = 0usize;
        for (qi, q) in fixture.questions.iter().enumerate() {
            let count = q.option_spans.len();
            let field = &fields_all[qi * WIDTH..(qi + 1) * WIDTH];
            let anchor = normalize_row(&add_round(
                &qvecs[qi * 4096..(qi + 1) * 4096],
                &global_hidden,
            )?);
            let field_norm = field
                .iter()
                .map(|v| {
                    let f = v.to_f32();
                    f * f
                })
                .sum::<f32>()
                .sqrt();
            for oi in 0..count {
                let i = q_base + oi;
                let option = &options_normed[i * WIDTH..(i + 1) * WIDTH];
                let lexical_anchor = normalize_row(&lexical_all[i * 4096..(i + 1) * 4096]);
                priors.push(bf16::from_f32(dot_f32(&lexical_anchor, &anchor)?));
                let option_norm = option
                    .iter()
                    .map(|v| {
                        let f = v.to_f32();
                        f * f
                    })
                    .sum::<f32>()
                    .sqrt();
                cosines.push(bf16::from_f32(
                    dot_f32(field, option)? / (field_norm * option_norm).max(1e-12),
                ));
                features.extend_from_slice(field);
                features.extend_from_slice(option);
                for c in 0..WIDTH {
                    features.push(bf16::from_f32(field[c].to_f32() * option[c].to_f32()));
                }
                for c in 0..WIDTH {
                    features.push(bf16::from_f32(
                        (field[c].to_f32() - option[c].to_f32()).abs(),
                    ));
                }
            }
            q_base += count;
        }
        self.upload(&features, &mut plan.features)?;
        self.gemm_rows(
            &w.scorer0_w,
            0..WIDTH,
            &plan.features,
            &mut plan.scorer_h,
            no,
            4 * WIDTH,
        )?;
        self.bias_add(&mut plan.scorer_h, &w.scorer0_b, 0, WIDTH)?;
        self.gelu(&mut plan.scorer_h, no, WIDTH)?;
        self.gemm_rows(
            &w.scorer3_w,
            0..1,
            &plan.scorer_h,
            &mut plan.scorer_out,
            no,
            WIDTH,
        )?;
        self.bias_add(&mut plan.scorer_out, &w.scorer3_b, 0, 1)?;
        let residual = self.read(&plan.scorer_out)?;

        let prior_scale = bf16::from_f32(w.prior_logit_scale.min((100.0f32).ln()).exp()).to_f32();
        let joint_scale = bf16::from_f32(w.joint_logit_scale.min((100.0f32).ln()).exp()).to_f32();
        let gate = bf16::from_f32(1.0 / (1.0 + (-w.residual_gate).exp())).to_f32();
        let mut logits: Vec<Vec<f32>> = Vec::with_capacity(nq);
        let mut i = 0usize;
        for q in &fixture.questions {
            let count = q.option_spans.len();
            let mut q_logits = Vec::with_capacity(count);
            for oi in 0..count {
                let prior = bf16::from_f32(prior_scale * priors[i + oi].to_f32());
                let joint = bf16::from_f32(joint_scale * cosines[i + oi].to_f32());
                let joint = bf16::from_f32(joint.to_f32() + residual[i + oi].to_f32());
                let gated = bf16::from_f32(gate * joint.to_f32());
                q_logits.push(bf16::from_f32(prior.to_f32() + gated.to_f32()).to_f32());
            }
            logits.push(q_logits);
            i += count;
        }
        Ok(logits)
    }

    /// The scoring epilogue on caller-supplied rows (forced common-input
    /// cell): the reference's own fields, routed options, lexical means,
    /// question vectors and global row.
    pub fn forced_logits(
        &self,
        plan: &mut JointPlan,
        fixture: &JointFixture,
        rows: ForcedLogits<'_>,
    ) -> Result<Vec<Vec<f32>>> {
        let ForcedLogits {
            fields_all,
            routed,
            lexical,
            qvecs,
            global,
        } = rows;
        ensure!(
            fields_all.len() == plan.questions * WIDTH
                && routed.len() == plan.options * WIDTH
                && lexical.len() == plan.options * 4096
                && qvecs.len() == plan.questions * 4096
                && global.len() == 4096,
            "forced logits extent"
        );
        self.upload(fields_all, &mut plan.small)?;
        self.upload(routed, &mut plan.routing[0])?;
        self.upload(lexical, &mut plan.lex)?;
        self.upload(qvecs, &mut plan.qvecs)?;
        self.upload(global, &mut plan.global_row)?;
        self.score_options(plan, fixture)
    }

    /// One decoder layer on caller-supplied rows (forced common-input cells).
    pub fn forced_decoder(
        &self,
        plan: &mut JointPlan,
        layer: usize,
        fields: &[bf16],
        memory: &[bf16],
    ) -> Result<Vec<f32>> {
        ensure!(
            fields.len() == plan.questions * WIDTH && memory.len() == plan.seq * WIDTH,
            "forced decoder extent"
        );
        self.upload(memory, &mut plan.memory)?;
        self.upload(fields, &mut plan.fields)?;
        self.decoder_layer(plan, layer)?;
        Ok(self
            .read(&plan.fields)?
            .iter()
            .map(|v| v.to_f32())
            .collect())
    }
}
