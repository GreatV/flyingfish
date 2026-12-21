use crate::backend::gpu::{CudaSlice, CudaStream};
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::sync::Arc;

pub struct RoutingWeights {
    pub query_norm_w: Arc<CudaSlice<bf16>>,
    pub query_norm_b: Arc<CudaSlice<bf16>>,
    pub memory_norm_w: Arc<CudaSlice<bf16>>,
    pub memory_norm_b: Arc<CudaSlice<bf16>>,
    pub attn_in_proj: Arc<CudaSlice<bf16>>,
    pub attn_in_proj_b: Arc<CudaSlice<bf16>>,
    pub attn_out_proj: Arc<CudaSlice<bf16>>,
    pub attn_out_proj_b: Arc<CudaSlice<bf16>>,
    pub ff0_w: Arc<CudaSlice<bf16>>,
    pub ff0_b: Arc<CudaSlice<bf16>>,
    pub ff3_w: Arc<CudaSlice<bf16>>,
    pub ff3_b: Arc<CudaSlice<bf16>>,
    pub ff_norm_w: Arc<CudaSlice<bf16>>,
    pub ff_norm_b: Arc<CudaSlice<bf16>>,
}

pub struct DecoderWeights {
    pub self_in_proj: Arc<CudaSlice<bf16>>,
    pub self_in_proj_b: Arc<CudaSlice<bf16>>,
    pub self_out_proj: Arc<CudaSlice<bf16>>,
    pub self_out_proj_b: Arc<CudaSlice<bf16>>,
    pub cross_in_proj: Arc<CudaSlice<bf16>>,
    pub cross_in_proj_b: Arc<CudaSlice<bf16>>,
    pub cross_out_proj: Arc<CudaSlice<bf16>>,
    pub cross_out_proj_b: Arc<CudaSlice<bf16>>,
    pub norm1_w: Arc<CudaSlice<bf16>>,
    pub norm1_b: Arc<CudaSlice<bf16>>,
    pub norm2_w: Arc<CudaSlice<bf16>>,
    pub norm2_b: Arc<CudaSlice<bf16>>,
    pub norm3_w: Arc<CudaSlice<bf16>>,
    pub norm3_b: Arc<CudaSlice<bf16>>,
    pub linear1_w: Arc<CudaSlice<bf16>>,
    pub linear1_b: Arc<CudaSlice<bf16>>,
    pub linear2_w: Arc<CudaSlice<bf16>>,
    pub linear2_b: Arc<CudaSlice<bf16>>,
}

pub struct JointWeights {
    pub hidden_norm_w: Arc<CudaSlice<bf16>>,
    pub hidden_norm_b: Arc<CudaSlice<bf16>>,
    pub memory_proj: Arc<CudaSlice<bf16>>,
    pub question_proj: Arc<CudaSlice<bf16>>,
    pub option_question_proj: Arc<CudaSlice<bf16>>,
    pub global_proj: Arc<CudaSlice<bf16>>,
    pub option_context_proj: Arc<CudaSlice<bf16>>,
    pub option_lexical_proj: Arc<CudaSlice<bf16>>,
    pub type_embedding: Arc<CudaSlice<bf16>>,
    pub field_norm_w: Arc<CudaSlice<bf16>>,
    pub field_norm_b: Arc<CudaSlice<bf16>>,
    pub option_norm_w: Arc<CudaSlice<bf16>>,
    pub option_norm_b: Arc<CudaSlice<bf16>>,
    pub option_summary_norm_w: Arc<CudaSlice<bf16>>,
    pub option_summary_norm_b: Arc<CudaSlice<bf16>>,
    pub scorer0_w: Arc<CudaSlice<bf16>>,
    pub scorer0_b: Arc<CudaSlice<bf16>>,
    pub scorer3_w: Arc<CudaSlice<bf16>>,
    pub scorer3_b: Arc<CudaSlice<bf16>>,
    pub prior_logit_scale: f32,
    pub joint_logit_scale: f32,
    pub residual_gate: f32,
    pub routing: Vec<RoutingWeights>,
    pub decoder: Vec<DecoderWeights>,
}

/// Uploads one BF16 [rows, cols] tensor from the published file.
pub fn upload2(
    view: &safetensors::SafeTensors,
    name: &str,
    shape: [usize; 2],
    stream: &Arc<CudaStream>,
) -> Result<Arc<CudaSlice<bf16>>> {
    let t = view.tensor(name)?;
    ensure!(
        t.dtype() == safetensors::Dtype::BF16 && t.shape() == shape,
        "joint tensor {name} dtype/shape mismatch: {:?} {:?}",
        t.dtype(),
        t.shape()
    );
    let host: Vec<bf16> = t
        .data()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])))
        .collect();
    let mut dev = stream.alloc_zeros::<bf16>(shape[0] * shape[1])?;
    stream.memcpy_htod(&host, &mut dev)?;
    Ok(Arc::new(dev))
}

/// Uploads one BF16 [n] tensor from the published file.
pub fn upload1(
    view: &safetensors::SafeTensors,
    name: &str,
    n: usize,
    stream: &Arc<CudaStream>,
) -> Result<Arc<CudaSlice<bf16>>> {
    let t = view.tensor(name)?;
    ensure!(
        t.dtype() == safetensors::Dtype::BF16 && t.shape() == [n],
        "joint tensor {name} dtype/shape mismatch: {:?} {:?}",
        t.dtype(),
        t.shape()
    );
    let host: Vec<bf16> = t
        .data()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])))
        .collect();
    let mut dev = stream.alloc_zeros::<bf16>(n)?;
    stream.memcpy_htod(&host, &mut dev)?;
    Ok(Arc::new(dev))
}

/// Reads one BF16 scalar from the published file.
pub fn scalar(view: &safetensors::SafeTensors, name: &str) -> Result<f32> {
    let t = view.tensor(name)?;
    let d = t.data();
    Ok(bf16::from_bits(u16::from_le_bytes([d[0], d[1]])).to_f32())
}

/// Loads the published joint-head weights as context views on `stream`.
pub fn load_joint_weights(
    model_dir: &std::path::Path,
    stream: &Arc<CudaStream>,
) -> Result<JointWeights> {
    let bytes = std::fs::read(model_dir.join("joint_head.safetensors"))
        .context("open joint_head.safetensors")?;
    let view = safetensors::SafeTensors::deserialize(&bytes)?;
    let routing = (0..2)
        .map(|i| {
            Ok(RoutingWeights {
                query_norm_w: upload1(
                    &view,
                    &format!("evidence_layers.{i}.query_norm.weight"),
                    1024,
                    stream,
                )?,
                query_norm_b: upload1(
                    &view,
                    &format!("evidence_layers.{i}.query_norm.bias"),
                    1024,
                    stream,
                )?,
                memory_norm_w: upload1(
                    &view,
                    &format!("evidence_layers.{i}.memory_norm.weight"),
                    1024,
                    stream,
                )?,
                memory_norm_b: upload1(
                    &view,
                    &format!("evidence_layers.{i}.memory_norm.bias"),
                    1024,
                    stream,
                )?,
                attn_in_proj: upload2(
                    &view,
                    &format!("evidence_layers.{i}.attention.in_proj_weight"),
                    [3072, 1024],
                    stream,
                )?,
                attn_in_proj_b: upload1(
                    &view,
                    &format!("evidence_layers.{i}.attention.in_proj_bias"),
                    3072,
                    stream,
                )?,
                attn_out_proj: upload2(
                    &view,
                    &format!("evidence_layers.{i}.attention.out_proj.weight"),
                    [1024, 1024],
                    stream,
                )?,
                attn_out_proj_b: upload1(
                    &view,
                    &format!("evidence_layers.{i}.attention.out_proj.bias"),
                    1024,
                    stream,
                )?,
                ff0_w: upload2(
                    &view,
                    &format!("evidence_layers.{i}.feedforward.0.weight"),
                    [4096, 1024],
                    stream,
                )?,
                ff0_b: upload1(
                    &view,
                    &format!("evidence_layers.{i}.feedforward.0.bias"),
                    4096,
                    stream,
                )?,
                ff3_w: upload2(
                    &view,
                    &format!("evidence_layers.{i}.feedforward.3.weight"),
                    [1024, 4096],
                    stream,
                )?,
                ff3_b: upload1(
                    &view,
                    &format!("evidence_layers.{i}.feedforward.3.bias"),
                    1024,
                    stream,
                )?,
                ff_norm_w: upload1(
                    &view,
                    &format!("evidence_layers.{i}.feedforward_norm.weight"),
                    1024,
                    stream,
                )?,
                ff_norm_b: upload1(
                    &view,
                    &format!("evidence_layers.{i}.feedforward_norm.bias"),
                    1024,
                    stream,
                )?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let decoder = (0..4)
        .map(|i| {
            Ok(DecoderWeights {
                self_in_proj: upload2(
                    &view,
                    &format!("layers.{i}.self_attn.in_proj_weight"),
                    [3072, 1024],
                    stream,
                )?,
                self_in_proj_b: upload1(
                    &view,
                    &format!("layers.{i}.self_attn.in_proj_bias"),
                    3072,
                    stream,
                )?,
                self_out_proj: upload2(
                    &view,
                    &format!("layers.{i}.self_attn.out_proj.weight"),
                    [1024, 1024],
                    stream,
                )?,
                self_out_proj_b: upload1(
                    &view,
                    &format!("layers.{i}.self_attn.out_proj.bias"),
                    1024,
                    stream,
                )?,
                cross_in_proj: upload2(
                    &view,
                    &format!("layers.{i}.multihead_attn.in_proj_weight"),
                    [3072, 1024],
                    stream,
                )?,
                cross_in_proj_b: upload1(
                    &view,
                    &format!("layers.{i}.multihead_attn.in_proj_bias"),
                    3072,
                    stream,
                )?,
                cross_out_proj: upload2(
                    &view,
                    &format!("layers.{i}.multihead_attn.out_proj.weight"),
                    [1024, 1024],
                    stream,
                )?,
                cross_out_proj_b: upload1(
                    &view,
                    &format!("layers.{i}.multihead_attn.out_proj.bias"),
                    1024,
                    stream,
                )?,
                norm1_w: upload1(&view, &format!("layers.{i}.norm1.weight"), 1024, stream)?,
                norm1_b: upload1(&view, &format!("layers.{i}.norm1.bias"), 1024, stream)?,
                norm2_w: upload1(&view, &format!("layers.{i}.norm2.weight"), 1024, stream)?,
                norm2_b: upload1(&view, &format!("layers.{i}.norm2.bias"), 1024, stream)?,
                norm3_w: upload1(&view, &format!("layers.{i}.norm3.weight"), 1024, stream)?,
                norm3_b: upload1(&view, &format!("layers.{i}.norm3.bias"), 1024, stream)?,
                linear1_w: upload2(
                    &view,
                    &format!("layers.{i}.linear1.weight"),
                    [4096, 1024],
                    stream,
                )?,
                linear1_b: upload1(&view, &format!("layers.{i}.linear1.bias"), 4096, stream)?,
                linear2_w: upload2(
                    &view,
                    &format!("layers.{i}.linear2.weight"),
                    [1024, 4096],
                    stream,
                )?,
                linear2_b: upload1(&view, &format!("layers.{i}.linear2.bias"), 1024, stream)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(JointWeights {
        hidden_norm_w: upload1(&view, "hidden_norm.weight", 4096, stream)?,
        hidden_norm_b: upload1(&view, "hidden_norm.bias", 4096, stream)?,
        memory_proj: upload2(&view, "memory_projection.weight", [1024, 4096], stream)?,
        question_proj: upload2(&view, "question_projection.weight", [1024, 4096], stream)?,
        option_question_proj: upload2(
            &view,
            "option_question_projection.weight",
            [1024, 4096],
            stream,
        )?,
        global_proj: upload2(&view, "global_projection.weight", [1024, 4096], stream)?,
        option_context_proj: upload2(
            &view,
            "option_context_projection.weight",
            [1024, 4096],
            stream,
        )?,
        option_lexical_proj: upload2(
            &view,
            "option_lexical_projection.weight",
            [1024, 4096],
            stream,
        )?,
        type_embedding: upload2(&view, "type_embedding.weight", [3, 1024], stream)?,
        field_norm_w: upload1(&view, "field_norm.weight", 1024, stream)?,
        field_norm_b: upload1(&view, "field_norm.bias", 1024, stream)?,
        option_norm_w: upload1(&view, "option_norm.weight", 1024, stream)?,
        option_norm_b: upload1(&view, "option_norm.bias", 1024, stream)?,
        option_summary_norm_w: upload1(&view, "option_summary_norm.weight", 1024, stream)?,
        option_summary_norm_b: upload1(&view, "option_summary_norm.bias", 1024, stream)?,
        scorer0_w: upload2(&view, "residual_scorer.0.weight", [1024, 4096], stream)?,
        scorer0_b: upload1(&view, "residual_scorer.0.bias", 1024, stream)?,
        scorer3_w: upload2(&view, "residual_scorer.3.weight", [1, 1024], stream)?,
        scorer3_b: upload1(&view, "residual_scorer.3.bias", 1, stream)?,
        prior_logit_scale: scalar(&view, "prior_logit_scale")?,
        joint_logit_scale: scalar(&view, "joint_logit_scale")?,
        residual_gate: scalar(&view, "residual_gate")?,
        routing,
        decoder,
    })
}

/// One question of a scored record: type id, question span and option spans
/// over the record token sequence.
pub struct JointQuestion {
    pub type_id: i32,
    pub qspan: [i32; 2],
    pub option_spans: Vec<[i32; 2]>,
}

/// A scored record fixture: token ids and the question/option spans.
pub struct JointFixture {
    pub ids: Vec<u32>,
    pub questions: Vec<JointQuestion>,
}

impl JointFixture {
    /// Parses the fixture JSON: `{"input_ids": [...], "spans": [{"type",
    /// "qspan", "option_spans"}, ...]}`.
    pub fn parse(text: &str) -> Result<Self> {
        let value: serde_json::Value = serde_json::from_str(text)?;
        let ids = value["input_ids"]
            .as_array()
            .context("input_ids missing")?
            .iter()
            .map(|v| {
                u32::try_from(v.as_i64().context("input id not integer")?)
                    .context("input id outside u32")
            })
            .collect::<Result<Vec<_>>>()?;
        let mut questions = Vec::new();
        for span in value["spans"].as_array().context("spans missing")? {
            let pair = |v: &serde_json::Value| -> Result<[i32; 2]> {
                let a = v.as_array().context("span not a pair")?;
                ensure!(a.len() == 2, "span pair extent");
                Ok([
                    i32::try_from(a[0].as_i64().context("span bound not integer")?)?,
                    i32::try_from(a[1].as_i64().context("span bound not integer")?)?,
                ])
            };
            let option_spans = span["option_spans"]
                .as_array()
                .context("option_spans missing")?
                .iter()
                .map(pair)
                .collect::<Result<Vec<_>>>()?;
            questions.push(JointQuestion {
                type_id: i32::try_from(span["type"].as_i64().context("type missing")?)?,
                qspan: pair(&span["qspan"])?,
                option_spans,
            });
        }
        ensure!(!ids.is_empty() && !questions.is_empty(), "empty fixture");
        for q in &questions {
            ensure!(
                q.type_id >= 0 && (q.type_id as usize) < 3 && !q.option_spans.is_empty(),
                "question type/options out of range"
            );
            for span in [q.qspan].into_iter().chain(q.option_spans.iter().copied()) {
                ensure!(
                    span[0] >= 0 && span[0] < span[1] && (span[1] as usize) <= ids.len(),
                    "span outside the token sequence"
                );
            }
        }
        Ok(Self { ids, questions })
    }

    /// Total option rows across all questions.
    pub fn total_options(&self) -> usize {
        self.questions.iter().map(|q| q.option_spans.len()).sum()
    }
}
