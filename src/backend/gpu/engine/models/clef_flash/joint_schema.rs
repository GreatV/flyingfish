//! Native joint schema head weights for clef-flash: the published BF16
//! tensors of joint_head.safetensors as context views, dims derived from
//! joint_head_config.json. Forward stages compose shared ops.

mod load;
mod ops;
mod run;

use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::CudaStream;
use anyhow::{Result, ensure};
use half::bf16;
pub use load::{JointFixture, JointWeights, load_joint_weights};
#[cfg(test)]
use ops::flat;
use std::sync::Arc;

/// The head-width, head-count, head-dimension and feed-forward constants the
/// loader's shape checks already pin.
const WIDTH: usize = 1024;
const HEADS: usize = 16;
const HEAD_DIM: usize = 64;
const FF: usize = 4096;

/// Per-fixture bindings: the three attention problems and the stage scratch.
pub struct JointPlan {
    flash_routing: crate::backend::gpu::ops::attention::flash::Flash,
    flash_cross: crate::backend::gpu::ops::attention::flash::Flash,
    flash_self: crate::backend::gpu::ops::attention::flash::Flash,
    /// Captured post-backbone hidden rows `[seq, 4096]` (hidden_norm input).
    pub hidden_src: CudaSlice<bf16>,
    normed: CudaSlice<bf16>,
    memory: CudaSlice<bf16>,
    memory_normed: CudaSlice<bf16>,
    kv_k: CudaSlice<bf16>,
    kv_v: CudaSlice<bf16>,
    k_hm: CudaSlice<bf16>,
    v_hm: CudaSlice<bf16>,
    dummy_q: CudaSlice<bf16>,
    q_proj: CudaSlice<bf16>,
    attn_out: CudaSlice<bf16>,
    proj_out: CudaSlice<bf16>,
    ff_hidden: CudaSlice<bf16>,
    small: CudaSlice<bf16>,
    small2: CudaSlice<bf16>,
    fields: CudaSlice<bf16>,
    routing: [CudaSlice<bf16>; 2],
    oq: CudaSlice<bf16>,
    global_row: CudaSlice<bf16>,
    features: CudaSlice<bf16>,
    scorer_h: CudaSlice<bf16>,
    scorer_out: CudaSlice<bf16>,
    qvecs: CudaSlice<bf16>,
    ctx: CudaSlice<bf16>,
    lex: CudaSlice<bf16>,
    gathered: CudaSlice<bf16>,
    qbegins: CudaSlice<i32>,
    qends: CudaSlice<i32>,
    begins: CudaSlice<i32>,
    ends: CudaSlice<i32>,
    lex_idx: CudaSlice<i32>,
    pub seq: usize,
    pub questions: usize,
    pub options: usize,
    gather_rows: usize,
}

impl JointPlan {
    /// Binds the attention problems and scratch for one fixture geometry.
    pub fn bind(
        stream: &Arc<CudaStream>,
        seq: usize,
        questions: usize,
        options: usize,
        gather_rows: usize,
    ) -> Result<Self> {
        ensure!(
            seq > 0 && questions > 0 && options >= questions && gather_rows > 0,
            "joint plan geometry: seq={seq} questions={questions} options={options} gather_rows={gather_rows}"
        );
        let score = crate::backend::gpu::ops::attention::flash::Score {
            scale: (HEAD_DIM as f32).sqrt().recip(),
            window_left: None,
            window_right: None,
        };
        let flash = |rows: usize, capacity: usize| {
            crate::backend::gpu::ops::attention::flash::Flash::new_with_score(
                stream.clone(),
                rows,
                HEADS,
                HEADS,
                HEAD_DIM,
                score,
                capacity,
            )
        };
        let alloc = |n: usize| stream.alloc_zeros::<bf16>(n);
        let big = seq * WIDTH;
        Ok(Self {
            flash_routing: flash(options, seq)?,
            flash_cross: flash(questions, seq)?,
            flash_self: flash(questions, questions)?,
            hidden_src: alloc(seq * 4096)?,
            normed: alloc(seq * 4096)?,
            memory: alloc(big)?,
            memory_normed: alloc(big)?,
            kv_k: alloc(big)?,
            kv_v: alloc(big)?,
            k_hm: alloc(HEADS * seq * HEAD_DIM)?,
            v_hm: alloc(HEADS * seq * HEAD_DIM)?,
            dummy_q: alloc(big)?,
            q_proj: alloc(options * WIDTH)?,
            attn_out: alloc(options * WIDTH)?,
            proj_out: alloc(options * WIDTH)?,
            ff_hidden: alloc(options * FF)?,
            small: alloc(options * WIDTH)?,
            small2: alloc(options * WIDTH)?,
            fields: alloc(questions * WIDTH)?,
            routing: [alloc(options * WIDTH)?, alloc(options * WIDTH)?],
            oq: alloc(questions * WIDTH)?,
            global_row: alloc(4096)?,
            features: alloc(options * 4 * WIDTH)?,
            scorer_h: alloc(options * WIDTH)?,
            scorer_out: alloc(options)?,
            qvecs: alloc(questions * 4096)?,
            ctx: alloc(options * 4096)?,
            lex: alloc(options * 4096)?,
            gathered: alloc(gather_rows * 4096)?,
            qbegins: stream.alloc_zeros::<i32>(questions)?,
            qends: stream.alloc_zeros::<i32>(questions)?,
            begins: stream.alloc_zeros::<i32>(options)?,
            ends: stream.alloc_zeros::<i32>(options)?,
            lex_idx: stream.alloc_zeros::<i32>(gather_rows)?,
            seq,
            questions,
            options,
            gather_rows,
        })
    }
}

/// The epilogue rows a forced logits-head cell consumes.
pub struct ForcedLogits<'a> {
    pub fields_all: &'a [bf16],
    pub routed: &'a [bf16],
    pub lexical: &'a [bf16],
    pub qvecs: &'a [bf16],
    pub global: &'a [bf16],
}

/// The scored-stage outputs at the frozen cell extents.
pub struct JointStages {
    /// memory_projection row 0.
    pub memory_row0: Vec<f32>,
    /// question_projection row 0.
    pub question_proj_row0: Vec<f32>,
    /// option_question_projection row 0 of the last question's call.
    pub option_question_last_row0: Vec<f32>,
    /// option_context_projection row 0 of the last question's call.
    pub option_context_last_row0: Vec<f32>,
    /// option_lexical_projection row 0 of the last question's call.
    pub option_lexical_last_row0: Vec<f32>,
    /// global_projection row.
    pub global: Vec<f32>,
    /// routing layer outputs `[options * 1024]`.
    pub routing: [Vec<f32>; 2],
    /// decoder layer outputs `[questions * 1024]`.
    pub decoder: [Vec<f32>; 4],
    /// field_norm row 0.
    pub fields_row0: Vec<f32>,
    /// per-question option logits.
    pub logits: Vec<Vec<f32>>,
    /// hidden_norm over the full sequence (disclosed measurement).
    pub hidden_norm_full: Vec<f32>,
}

/// The shared op kernels the head launches directly.
pub(crate) struct JointOps {
    bias_add: cudarc::driver::CudaFunction,
    gelu: cudarc::driver::CudaFunction,
    pack_split: cudarc::driver::CudaFunction,
    gather: cudarc::driver::CudaFunction,
    mean_span: cudarc::driver::CudaFunction,
}

impl JointOps {
    pub(crate) fn new(ctx: &Arc<cudarc::driver::CudaContext>) -> Result<Self> {
        let common = crate::backend::gpu::cubin::module(ctx, "q38_common")?;
        let vision = crate::backend::gpu::cubin::module(ctx, "vision_ops")?;
        Ok(Self {
            bias_add: common.load_function("q38_bias_add")?,
            gelu: common.load_function("q38_gelu")?,
            pack_split: vision.load_function("vision_pack_split")?,
            gather: vision.load_function("vision_row_gather")?,
            mean_span: common.load_function("mean_span_rows")?,
        })
    }
}

/// Span-mean operands: the source rows, the device span bounds and the
/// destination, with the derived widths.
pub struct SpanMean<'a> {
    pub x: &'a CudaSlice<bf16>,
    pub begins: &'a CudaSlice<i32>,
    pub ends: &'a CudaSlice<i32>,
    pub out: &'a mut CudaSlice<bf16>,
    pub spans: usize,
    pub width: usize,
}

/// One bound head execution over the shared ops; the caller owns the plan.
pub struct JointRun<'a> {
    stream: &'a Arc<CudaStream>,
    blas: &'a crate::backend::gpu::ops::blas::Blas,
    common: &'a crate::backend::gpu::ops::common::CommonOpsRef,
    ops: &'a JointOps,
    w: &'a JointWeights,
}

/// Per-span row means of a BF16 [rows, width] slice: F32 accumulation over
/// each [begin, end) row range, BF16 result rows. Spans are device i32 pairs.
pub fn mean_span_rows(
    stream: &Arc<CudaStream>,
    kernel: &cudarc::driver::CudaFunction,
    m: SpanMean<'_>,
) -> Result<()> {
    use crate::backend::gpu::{DevicePtr, LaunchConfig, PushKernelArg};
    let SpanMean {
        x,
        begins,
        ends,
        out,
        spans,
        width,
    } = m;
    ensure!(
        x.len() >= begins.len() * width
            && out.len() == spans * width
            && begins.len() == spans
            && ends.len() == spans,
        "mean_span_rows extent mismatch: x={} spans={spans} width={width} out={}",
        x.len(),
        out.len()
    );
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(&x.device_ptr(stream).0)
            .arg(&begins.device_ptr(stream).0)
            .arg(&ends.device_ptr(stream).0)
            .arg(&out.device_ptr(stream).0)
            .arg(&(width as i32))
            .launch(LaunchConfig {
                grid_dim: (spans as u32, width.div_ceil(256) as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
