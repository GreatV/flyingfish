//! Latent window attention: batch-1 decode over the per-layer ring of FP8
//! latent K rows with one attention sink per head
//! (kernels/attention/latent_window_attention.cu). Semantics per the DeepSeek-V4.1-Flash
//! model definition (publisher inference/model.py Attention.forward,
//! _window_kv and get_window_topk_idxs): the visible window is the ring in
//! oldest-first order, the sink enters the softmax denominator only, the value
//! is the K content itself, and the output tail gets the inverse RoPE.
//! The same module stages the ring and the attention output: the ring write
//! (per-32 E4M3/E8M0 quantization placed at the position's slot), the visible
//! slot list, the adjacent-pair rotary on the tail, and the block-diagonal
//! wo_a group projection of the quantized attention output.
use crate::backend::cuda::engine::contracts::Position;
use crate::backend::cuda::engine::contracts::Tensor;
use crate::backend::cuda::engine::contracts::TensorMut;
use crate::backend::cuda::engine::contracts::dense_layout;
use crate::backend::cuda::engine::contracts::no_overlap;
use crate::backend::cuda::engine::cubin;
use crate::backend::cuda::ops::common::{Fp16Fault, fp16_fault, run_fp16_fault};
use crate::backend::gpu::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use anyhow::{Result, ensure};
use half::bf16;
use std::sync::Arc;

pub(crate) struct BlockWindow {
    pub codes: crate::backend::gpu::CudaSlice<u8>,
    pub scales: crate::backend::gpu::CudaSlice<u8>,
    pub slots: crate::backend::gpu::CudaSlice<i32>,
}

impl BlockWindow {
    pub(crate) fn new(
        stream: &Arc<CudaStream>,
        window: usize,
        width: usize,
        rows: usize,
    ) -> Result<Self> {
        ensure!(
            window > 0 && rows > 0 && width > 0 && width.is_multiple_of(32),
            "block window geometry"
        );
        let capacity = window
            .checked_add(rows)
            .ok_or_else(|| anyhow::anyhow!("block window extent overflow"))?;
        let bytes = capacity
            .checked_mul(width)
            .ok_or_else(|| anyhow::anyhow!("block window byte overflow"))?;
        ensure!(
            capacity <= i32::MAX as usize,
            "block window capacity overflow"
        );
        Ok(Self {
            codes: stream.alloc_zeros(bytes)?,
            scales: stream.alloc_zeros(bytes / 32)?,
            slots: stream.alloc_zeros(capacity)?,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct IndexedInputs {
    pub window: LwaInputs,
    pub packed: Tensor<u8, 2>,
    pub scales: Tensor<u8, 2>,
    pub selected: Tensor<i32, 2>,
    pub committed: Tensor<u32, 1>,
    pub sequence: crate::backend::cuda::engine::contracts::SeqRef,
    pub ratio: u32,
}

pub(crate) struct IndexedAttentionPlan {
    kernel: CudaFunction,
    inputs: IndexedInputs,
    output: Tensor<bf16, 2>,
    shape: [i32; 8],
    scale: f32,
    grid: LaunchConfig,
    fp16_fault: Fp16Fault,
}

impl IndexedAttentionPlan {
    pub(crate) fn new(
        kernel: &CudaFunction,
        fp16_fault: Fp16Fault,
        inputs: IndexedInputs,
        output: Tensor<bf16, 2>,
        query: u32,
    ) -> Result<Self> {
        let dims = validate(inputs.window, &output)?;
        let capacity = inputs.packed.shape[0];
        require_dense(&inputs.packed, "compressed codes")?;
        require_dense(&inputs.scales, "compressed scales")?;
        require_dense(&inputs.selected, "compressed selection")?;
        require_dense(&inputs.committed, "compressed count")?;
        inputs.sequence.validate()?;
        ensure!(
            dims.head_dim == 512
                && dims.window == 128
                && inputs.packed.shape == [capacity, 256]
                && inputs.scales.shape == [capacity, 32]
                && inputs.selected.shape[1] == 512
                && query < inputs.selected.shape[0]
                && inputs.committed.shape == [1]
                && matches!(inputs.ratio, 1 | 2),
            "indexed attention requires D512/W128, native FP4-per16, and a valid query row"
        );
        for (ptr, bytes) in [
            (inputs.packed.ptr, inputs.packed.span_bytes),
            (inputs.scales.ptr, inputs.scales.span_bytes),
            (inputs.selected.ptr, inputs.selected.span_bytes),
            (inputs.committed.ptr, inputs.committed.span_bytes),
            (inputs.sequence.ptr, 32),
            (inputs.window.q.ptr, inputs.window.q.span_bytes),
            (inputs.window.sink.ptr, inputs.window.sink.span_bytes),
            (
                inputs.window.inv_rotary.ptr,
                inputs.window.inv_rotary.span_bytes,
            ),
            (inputs.window.k_codes.ptr, inputs.window.k_codes.span_bytes),
            (
                inputs.window.k_scales.ptr,
                inputs.window.k_scales.span_bytes,
            ),
        ] {
            ensure!(
                crate::backend::cuda::engine::contracts::spans_disjoint(
                    ptr,
                    bytes,
                    output.ptr,
                    output.span_bytes
                )?,
                "indexed attention output aliases an input"
            );
        }
        let shape = [
            dims.heads,
            dims.head_dim,
            dims.window,
            capacity,
            inputs.ratio,
            query,
            dims.rope_tail,
            inputs.selected.shape[0],
        ];
        ensure!(
            shape.iter().all(|&v| v <= i32::MAX as u32),
            "indexed attention extent overflow"
        );
        Ok(Self {
            kernel: kernel.clone(),
            inputs,
            output,
            shape: shape.map(|v| v as i32),
            scale: (dims.head_dim as f32).sqrt().recip(),
            grid: LaunchConfig {
                grid_dim: (dims.heads, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: (2 * dims.head_dim + dims.window + 512) * 4,
            },
            fp16_fault,
        })
    }

    pub(crate) fn run(&self, stream: &Arc<CudaStream>) -> Result<()> {
        let v = self.inputs;
        run_fp16_fault(&self.fp16_fault, stream, || unsafe {
            stream
                .launch_builder(&self.kernel)
                .arg(&v.window.q.ptr)
                .arg(&v.window.k_codes.ptr)
                .arg(&v.window.k_scales.ptr)
                .arg(&v.packed.ptr)
                .arg(&v.scales.ptr)
                .arg(&v.selected.ptr)
                .arg(&v.committed.ptr)
                .arg(&v.window.sink.ptr)
                .arg(&v.window.inv_rotary.ptr)
                .arg(&v.sequence.ptr)
                .arg(&self.output.ptr)
                .arg(&self.shape[0])
                .arg(&self.shape[1])
                .arg(&self.shape[2])
                .arg(&self.shape[3])
                .arg(&self.shape[4])
                .arg(&self.shape[5])
                .arg(&self.shape[6])
                .arg(&self.scale)
                .launch(self.grid)?;
            Ok(())
        })
    }
}

/// Threads per latent window attention block.
const LWA_THREADS: u32 = 256;
/// E4M3 codes per E8M0 scale along the head vector.
const SCALE_BLOCK: u32 = 32;
/// Dynamic shared bytes one block may request below the 48 KB limit.
const LWA_SHARED_LIMIT: u64 = 48 * 1024 - 1024;

/// Inputs of one latent window attention call.
#[derive(Clone, Copy)]
pub struct LwaInputs {
    /// `[heads, head_dim]` bf16 post-RoPE query.
    pub q: Tensor<bf16, 2>,
    /// `[window, head_dim]` E4M3 codes of the ring rows.
    pub k_codes: Tensor<u8, 2>,
    /// `[window, head_dim/32]` E8M0 scales of the ring rows.
    pub k_scales: Tensor<u8, 2>,
    /// `[slots]` visible ring slot ids, oldest first.
    pub slot_ids: Tensor<i32, 1>,
    /// `[heads]` f32 per-head attention sink.
    pub sink: Tensor<f32, 1>,
    /// `[rope_tail]` f32 interleaved (cos, sin) of the inverse RoPE angle.
    pub inv_rotary: Tensor<f32, 1>,
}

/// Derived extents of one call.
#[derive(Debug)]
struct LwaDims {
    heads: u32,
    head_dim: u32,
    window: u32,
    slots: u32,
    rope_tail: u32,
}

fn require_dense<T: Copy, const R: usize>(tensor: &Tensor<T, R>, name: &str) -> Result<()> {
    tensor.validate()?;
    let (stride, _) = dense_layout(tensor.shape)?;
    ensure!(
        tensor.stride == stride,
        "latent window attention {name} must be dense: stride {:?} != {:?}",
        tensor.stride,
        stride
    );
    Ok(())
}

/// Validate the call extents against each other.
fn validate(inputs: LwaInputs, out: &Tensor<bf16, 2>) -> Result<LwaDims> {
    require_dense(&inputs.q, "q")?;
    require_dense(&inputs.k_codes, "k_codes")?;
    require_dense(&inputs.k_scales, "k_scales")?;
    require_dense(&inputs.slot_ids, "slot_ids")?;
    require_dense(&inputs.sink, "sink")?;
    require_dense(&inputs.inv_rotary, "inv_rotary")?;
    require_dense(out, "out")?;
    let heads = inputs.q.shape[0];
    let head_dim = inputs.q.shape[1];
    ensure!(
        heads >= 1,
        "latent window attention heads {heads} is below 1"
    );
    ensure!(
        head_dim >= 1,
        "latent window attention head_dim {head_dim} is below 1"
    );
    ensure!(
        head_dim.is_multiple_of(SCALE_BLOCK),
        "latent window attention head_dim {head_dim} must be a multiple of {SCALE_BLOCK} for one E8M0 scale per {SCALE_BLOCK} codes"
    );
    let window = inputs.k_codes.shape[0];
    ensure!(
        inputs.k_codes.shape[1] == head_dim,
        "latent window attention k_codes shape {:?} != expected [{}, {}]",
        inputs.k_codes.shape,
        window,
        head_dim
    );
    let nblocks = head_dim / SCALE_BLOCK;
    ensure!(
        inputs.k_scales.shape == [window, nblocks],
        "latent window attention k_scales shape {:?} != expected [{}, {}]",
        inputs.k_scales.shape,
        window,
        nblocks
    );
    let slots = inputs.slot_ids.shape[0];
    ensure!(
        slots >= 1 && slots <= window,
        "latent window attention slots {slots} outside 1..={window}"
    );
    ensure!(
        inputs.sink.shape[0] == heads,
        "latent window attention sink len {} != heads {heads}",
        inputs.sink.shape[0]
    );
    let rope_tail = inputs.inv_rotary.shape[0];
    ensure!(
        rope_tail.is_multiple_of(2),
        "latent window attention rope_tail {rope_tail} must be even"
    );
    ensure!(
        rope_tail <= head_dim,
        "latent window attention rope_tail {rope_tail} exceeds head_dim {head_dim}"
    );
    ensure!(
        out.shape == [heads, head_dim],
        "latent window attention out shape {:?} != expected [{}, {}]",
        out.shape,
        heads,
        head_dim
    );
    Ok(LwaDims {
        heads,
        head_dim,
        window,
        slots,
        rope_tail,
    })
}

/// Ring write extents against each other; the quant parameters (one E8M0
/// scale per 32 codes) are checked here.
fn validate_ring_write(
    kv: &Tensor<bf16, 2>,
    position: i32,
    codes: &Tensor<u8, 2>,
    scales: &Tensor<u8, 2>,
) -> Result<()> {
    require_dense(kv, "ring kv")?;
    require_dense(codes, "ring codes")?;
    require_dense(scales, "ring scales")?;
    let rows = kv.shape[0];
    let head_dim = kv.shape[1];
    let window = codes.shape[0];
    ensure!(rows >= 1, "latent ring write rows {rows} is below 1");
    // Rows `window` apart share a slot; one launch writes each slot at most once.
    ensure!(
        rows <= window,
        "latent ring write rows {rows} exceed the {window}-slot window"
    );
    ensure!(
        head_dim.is_multiple_of(SCALE_BLOCK),
        "latent ring write head_dim {head_dim} must be a multiple of {SCALE_BLOCK} for one E8M0 scale per {SCALE_BLOCK} codes"
    );
    let nblocks = head_dim / SCALE_BLOCK;
    ensure!(
        codes.shape == [window, head_dim],
        "latent ring write codes shape {:?} != expected [{}, {}]",
        codes.shape,
        window,
        head_dim
    );
    ensure!(
        scales.shape == [window, nblocks],
        "latent ring write scales shape {:?} != expected [{}, {}]",
        scales.shape,
        window,
        nblocks
    );
    ensure!(
        position >= 0,
        "latent ring write position {position} is negative"
    );
    no_overlap(kv, codes, "ring kv", "ring codes")?;
    no_overlap(kv, scales, "ring kv", "ring scales")?;
    no_overlap(codes, scales, "ring codes", "ring scales")?;
    Ok(())
}

/// Block-diagonal group projection extents against each other, including the
/// 32-divisibility that keeps one weight scale block inside one group.
fn validate_group_project(
    act_codes: &Tensor<u8, 3>,
    act_scales: &Tensor<u8, 3>,
    w_codes: &Tensor<u8, 2>,
    w_scales: &Tensor<u8, 2>,
    out: &Tensor<bf16, 2>,
) -> Result<()> {
    require_dense(act_codes, "group act codes")?;
    require_dense(act_scales, "group act scales")?;
    require_dense(w_codes, "group weight codes")?;
    require_dense(w_scales, "group weight scales")?;
    require_dense(out, "group out")?;
    let rows = act_codes.shape[0];
    let groups = act_codes.shape[1];
    let width = act_codes.shape[2];
    let rank_rows = w_codes.shape[0];
    ensure!(
        rows >= 1 && groups >= 1,
        "latent group project rows {rows} or groups {groups} are below 1"
    );
    ensure!(
        width.is_multiple_of(SCALE_BLOCK * 8),
        "latent group project width {width} must be a multiple of {} so that every stride lane owns a contiguous partial (one E8M0 scale per {SCALE_BLOCK} codes)",
        SCALE_BLOCK * 8
    );
    let rank_rows_u32 = rank_rows / groups;
    let rank = rank_rows_u32 as usize;
    ensure!(
        rank_rows_u32 >= 1 && rank_rows == rank_rows_u32 * groups,
        "latent group project weight rows {rank_rows} are not a multiple of groups {groups}"
    );
    ensure!(
        rank.is_multiple_of(SCALE_BLOCK as usize),
        "latent group project rank {rank} must be a multiple of {SCALE_BLOCK} so one 32x32 weight scale block never spans two groups"
    );
    let nblocks = width / SCALE_BLOCK;
    ensure!(
        act_scales.shape == [rows, groups, nblocks],
        "latent group project act scales shape {:?} != expected [{rows}, {groups}, {nblocks}]",
        act_scales.shape
    );
    ensure!(
        w_codes.shape[1] == width,
        "latent group project weight codes width {} != activation width {width}",
        w_codes.shape[1]
    );
    ensure!(
        w_scales.shape == [rank_rows / SCALE_BLOCK, nblocks],
        "latent group project weight scales shape {:?} != expected [{}, {nblocks}]",
        w_scales.shape,
        rank_rows / SCALE_BLOCK
    );
    ensure!(
        out.shape == [rows, rank_rows],
        "latent group project out shape {:?} != expected [{rows}, {rank_rows}]",
        out.shape
    );
    no_overlap(act_codes, out, "group act codes", "group out")?;
    no_overlap(act_scales, out, "group act scales", "group out")?;
    no_overlap(w_codes, out, "group weight codes", "group out")?;
    no_overlap(w_scales, out, "group weight scales", "group out")?;
    Ok(())
}

pub(crate) struct CausalWindow {
    pub q: Tensor<bf16, 3>,
    pub kv: Tensor<bf16, 2>,
    pub rotary: Tensor<f32, 2>,
    pub sink: Tensor<f32, 1>,
    pub ring: TensorMut<u8, 2>,
    pub ring_scales: TensorMut<u8, 2>,
    pub chunk: TensorMut<u8, 2>,
    pub scales: TensorMut<u8, 2>,
    pub out: TensorMut<bf16, 3>,
    pub seq: crate::backend::cuda::engine::contracts::SeqRef,
}

/// Latent window attention over a ring of FP8 latent K rows.
pub struct LatentWindowAttention {
    pub(crate) indexed: CudaFunction,
    kernel: CudaFunction,
    kernel_mma: CudaFunction,
    ring_write: CudaFunction,
    act_quant: CudaFunction,
    causal_prefill: CudaFunction,
    commit_prefill: CudaFunction,
    window_slots: CudaFunction,
    block_slots: CudaFunction,
    group_project: CudaFunction,
    exact_group_project: CudaFunction,
    fp16_fault: Fp16Fault,
    exact_fp16_fault: Fp16Fault,
}

impl LatentWindowAttention {
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = cubin::module(ctx, "latent_window_attention")?;
        let exact_module = cubin::module(ctx, "fp8_linear")?;
        Ok(Self {
            indexed: module.load_function("latent_indexed_attention")?,
            kernel: module.load_function("latent_window_attention")?,
            kernel_mma: module.load_function("latent_window_attention_mma")?,
            ring_write: module.load_function("latent_ring_write")?,
            act_quant: module.load_function("latent_act_quant")?,
            causal_prefill: module.load_function("latent_window_causal_prefill")?,
            commit_prefill: module.load_function("latent_window_commit_prefill")?,
            window_slots: module.load_function("latent_window_slots")?,
            block_slots: module.load_function("latent_block_slots")?,
            group_project: module.load_function("latent_group_project")?,
            exact_group_project: exact_module.load_function("fp8_block_grouped_e8m0_32_exact")?,
            fp16_fault: fp16_fault(ctx, &module, "latent window attention")?,
            exact_fp16_fault: fp16_fault(ctx, &exact_module, "latent group projection")?,
        })
    }

    pub(crate) fn indexed_plan(
        &self,
        inputs: IndexedInputs,
        output: Tensor<bf16, 2>,
        query: u32,
    ) -> Result<IndexedAttentionPlan> {
        IndexedAttentionPlan::new(
            &self.indexed,
            self.fp16_fault.clone(),
            inputs,
            output,
            query,
        )
    }

    /// Attention of one query over the visible ring slots.
    ///
    /// `slot_ids` holds the visible ring slot ids oldest first, `inv_rotary`
    /// the interleaved (cos, sin) factors of the inverse RoPE angle.
    pub fn run<const MMA: bool>(
        &self,
        stream: &Arc<CudaStream>,
        inputs: LwaInputs,
        out: &mut TensorMut<bf16, 2>,
        p_mode: i32,
        position: Position,
    ) -> Result<()> {
        let (sequence, position) = position.arguments()?;
        let dims = validate(inputs, &out.0)?;
        ensure!(
            !MMA || (dims.head_dim.is_multiple_of(64) && p_mode == 0),
            "MMA window attention requires width divisible by 64 and BF16 probabilities"
        );
        no_overlap(&inputs.q, &out.0, "q", "out")?;
        no_overlap(&inputs.k_codes, &out.0, "k_codes", "out")?;
        no_overlap(&inputs.k_scales, &out.0, "k_scales", "out")?;
        no_overlap(&inputs.slot_ids, &out.0, "slot_ids", "out")?;
        no_overlap(&inputs.sink, &out.0, "sink", "out")?;
        no_overlap(&inputs.inv_rotary, &out.0, "inv_rotary", "out")?;
        let shared =
            (2 * u64::from(dims.head_dim) + u64::from(dims.window)) * 4 + if MMA { 512 } else { 0 };
        ensure!(
            shared <= LWA_SHARED_LIMIT,
            "latent window attention shared staging {shared} B exceeds the {LWA_SHARED_LIMIT} B limit (head_dim {}, window {})",
            dims.head_dim,
            dims.window
        );
        // softmax_scale = head_dim^-0.5 (model definition, Attention.__init__).
        let scale = 1.0f32 / (dims.head_dim as f32).sqrt();
        let (heads, head_dim, window, slots, rope_tail) = (
            i32::try_from(dims.heads)?,
            i32::try_from(dims.head_dim)?,
            i32::try_from(dims.window)?,
            i32::try_from(dims.slots)?,
            i32::try_from(dims.rope_tail)?,
        );
        run_fp16_fault(&self.fp16_fault, stream, || unsafe {
            stream
                .launch_builder(if MMA { &self.kernel_mma } else { &self.kernel })
                .arg(&inputs.q.ptr)
                .arg(&inputs.k_codes.ptr)
                .arg(&inputs.k_scales.ptr)
                .arg(&inputs.slot_ids.ptr)
                .arg(&inputs.sink.ptr)
                .arg(&inputs.inv_rotary.ptr)
                .arg(&out.0.ptr)
                .arg(&heads)
                .arg(&head_dim)
                .arg(&window)
                .arg(&slots)
                .arg(&rope_tail)
                .arg(&scale)
                .arg(&p_mode)
                .arg(&sequence)
                .arg(&position)
                .launch(LaunchConfig {
                    grid_dim: (dims.heads, 1, 1),
                    block_dim: (LWA_THREADS, 1, 1),
                    shared_mem_bytes: shared as u32,
                })?;
            Ok(())
        })
    }

    /// Ring write: quantize the post-RoPE K rows per 32 (E4M3 codes, one E8M0
    /// scale per block) and place row `r` at ring slot `(position + r) % window`.
    pub fn ring_write(
        &self,
        stream: &Arc<CudaStream>,
        kv: Tensor<bf16, 2>,
        position: Position,
        codes: &mut TensorMut<u8, 2>,
        scales: &mut TensorMut<u8, 2>,
    ) -> Result<()> {
        let (sequence, position) = position.arguments()?;
        validate_ring_write(&kv, position, &codes.0, &scales.0)?;
        let rows = kv.shape[0];
        let head_dim = kv.shape[1];
        let window = codes.0.shape[0];
        let groups = (head_dim / SCALE_BLOCK) as usize;
        let warps = rows as usize * groups;
        unsafe {
            stream
                .launch_builder(&self.ring_write)
                .arg(&kv.ptr)
                .arg(&codes.0.ptr)
                .arg(&scales.0.ptr)
                .arg(&position)
                .arg(&i32::try_from(rows)?)
                .arg(&i32::try_from(head_dim)?)
                .arg(&i32::try_from(window)?)
                .arg(&sequence)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(warps.div_ceil(8))?, 1, 1),
                    block_dim: (LWA_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Per-32 E4M3/E8M0 quantization of `x` rows into linear codes and scales.
    pub fn act_quant(
        &self,
        stream: &Arc<CudaStream>,
        x: Tensor<bf16, 2>,
        codes: &mut TensorMut<u8, 2>,
        scales: &mut TensorMut<u8, 2>,
    ) -> Result<()> {
        require_dense(&x, "quant input")?;
        require_dense(&codes.0, "quant codes")?;
        require_dense(&scales.0, "quant scales")?;
        let rows = x.shape[0];
        let width = x.shape[1];
        ensure!(rows >= 1, "latent act quant rows {rows} is below 1");
        ensure!(
            width.is_multiple_of(SCALE_BLOCK),
            "latent act quant width {width} must be a multiple of {SCALE_BLOCK} for one E8M0 scale per {SCALE_BLOCK} codes"
        );
        let nblocks = width / SCALE_BLOCK;
        ensure!(
            codes.0.shape == [rows, width],
            "latent act quant codes shape {:?} != expected [{}, {}]",
            codes.0.shape,
            rows,
            width
        );
        ensure!(
            scales.0.shape == [rows, nblocks],
            "latent act quant scales shape {:?} != expected [{}, {}]",
            scales.0.shape,
            rows,
            nblocks
        );
        no_overlap(&x, &codes.0, "quant input", "quant codes")?;
        no_overlap(&x, &scales.0, "quant input", "quant scales")?;
        no_overlap(&codes.0, &scales.0, "quant codes", "quant scales")?;
        let warps = rows as usize * nblocks as usize;
        unsafe {
            stream
                .launch_builder(&self.act_quant)
                .arg(&x.ptr)
                .arg(&codes.0.ptr)
                .arg(&scales.0.ptr)
                .arg(&(rows as i64))
                .arg(&i32::try_from(width)?)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(warps.div_ceil(8))?, 1, 1),
                    block_dim: (LWA_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    pub(crate) fn causal_window(&self, s: &Arc<CudaStream>, mut call: CausalWindow) -> Result<()> {
        let [rows, heads, dim] = call.q.shape;
        let [window, _] = call.ring.0.shape;
        let tail = call.rotary.shape[1];
        ensure!(
            (2..=65535).contains(&rows)
                && heads > 0
                && dim > 0
                && dim.is_multiple_of(32)
                && window > 0
                && tail <= dim
                && tail.is_multiple_of(2)
                && call.kv.shape == [rows, dim]
                && call.ring.0.shape == [window, dim]
                && call.ring_scales.0.shape == [window, dim / 32]
                && call.chunk.0.shape == [rows, dim]
                && call.scales.0.shape == [rows, dim / 32]
                && call.rotary.shape == [rows, tail]
                && call.sink.shape == [heads]
                && call.out.0.shape == call.q.shape,
            "causal window extent mismatch"
        );
        call.seq.validate()?;
        require_dense(&call.q, "queries")?;
        require_dense(&call.kv, "keys")?;
        require_dense(&call.rotary, "inverse rotary")?;
        require_dense(&call.sink, "attention sink")?;
        require_dense(&call.out.0, "output")?;
        for t in [
            &call.ring.0,
            &call.ring_scales.0,
            &call.chunk.0,
            &call.scales.0,
        ] {
            require_dense(t, "quantized KV")?;
        }
        ensure!(
            (call.ring.0.ptr | call.chunk.0.ptr).is_multiple_of(4),
            "unaligned causal ring copy"
        );
        let writes = [
            (call.ring.0.ptr, call.ring.0.span_bytes),
            (call.ring_scales.0.ptr, call.ring_scales.0.span_bytes),
            (call.chunk.0.ptr, call.chunk.0.span_bytes),
            (call.scales.0.ptr, call.scales.0.span_bytes),
            (call.out.0.ptr, call.out.0.span_bytes),
        ];
        let reads = [
            (call.q.ptr, call.q.span_bytes),
            (call.kv.ptr, call.kv.span_bytes),
            (call.rotary.ptr, call.rotary.span_bytes),
            (call.sink.ptr, call.sink.span_bytes),
            (call.seq.ptr, 32),
        ];
        for (i, &(addr, bytes)) in writes.iter().enumerate() {
            for &(other, count) in reads.iter().chain(&writes[..i]) {
                ensure!(
                    crate::backend::cuda::engine::contracts::spans_disjoint(
                        addr, bytes, other, count
                    )?,
                    "causal window operands overlap"
                );
            }
        }
        let shared = (2 * u64::from(dim) + u64::from(window) + u64::from(rows)) * 4;
        ensure!(
            shared <= LWA_SHARED_LIMIT && u64::from(rows) * u64::from(dim / 32) <= i32::MAX as u64,
            "causal window launch bounds"
        );
        let h = i32::try_from(heads)?;
        let d = i32::try_from(dim)?;
        let w = i32::try_from(window)?;
        let t = i32::try_from(tail)?;
        let scale = 1.0 / (dim as f32).sqrt();
        self.act_quant(s, call.kv, &mut call.chunk, &mut call.scales)?;
        run_fp16_fault(&self.fp16_fault, s, || unsafe {
            s.launch_builder(&self.causal_prefill)
                .arg(&call.q.ptr)
                .arg(&call.ring.0.ptr)
                .arg(&call.ring_scales.0.ptr)
                .arg(&call.chunk.0.ptr)
                .arg(&call.scales.0.ptr)
                .arg(&call.sink.ptr)
                .arg(&call.rotary.ptr)
                .arg(&call.out.0.ptr)
                .arg(&call.seq.ptr)
                .arg(&h)
                .arg(&d)
                .arg(&w)
                .arg(&t)
                .arg(&scale)
                .launch(LaunchConfig {
                    grid_dim: (heads, rows, 1),
                    block_dim: (LWA_THREADS, 1, 1),
                    shared_mem_bytes: shared as u32,
                })?;
            Ok(())
        })?;
        unsafe {
            s.launch_builder(&self.commit_prefill)
                .arg(&call.chunk.0.ptr)
                .arg(&call.scales.0.ptr)
                .arg(&call.ring.0.ptr)
                .arg(&call.ring_scales.0.ptr)
                .arg(&call.seq.ptr)
                .arg(&d)
                .arg(&w)
                .launch(LaunchConfig {
                    grid_dim: (rows, 1, 1),
                    block_dim: (LWA_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    pub(crate) fn block_slots(
        &self,
        stream: &Arc<CudaStream>,
        slots: &mut TensorMut<i32, 1>,
        sequence: crate::backend::cuda::engine::contracts::SeqRef,
        window: usize,
        rows: usize,
    ) -> Result<()> {
        sequence.validate()?;
        require_dense(&slots.0, "block window slots")?;
        ensure!(
            window > 0 && rows > 0 && window.checked_add(rows) == Some(slots.0.shape[0] as usize),
            "block slot extent"
        );
        ensure!(
            slots.0.shape[0] <= i32::MAX as u32,
            "block slot capacity overflow"
        );
        unsafe {
            stream
                .launch_builder(&self.block_slots)
                .arg(&slots.0.ptr)
                .arg(&sequence.ptr)
                .arg(&(window as i32))
                .arg(&(rows as i32))
                .launch(super::super::super::ops::common::flat(window + rows))?;
        }
        Ok(())
    }

    /// The visible ring slots of the query at `position`, oldest first; the
    /// caller exposes `min(position + 1, window)` of the buffer.
    pub fn window_slots(
        &self,
        stream: &Arc<CudaStream>,
        slots: &mut TensorMut<i32, 1>,
        position: Position,
    ) -> Result<()> {
        let (sequence, position) = position.arguments()?;
        require_dense(&slots.0, "window slots")?;
        let window = slots.0.shape[0];
        ensure!(
            window >= 1,
            "latent window slots window {window} is below 1"
        );
        ensure!(
            position >= 0,
            "latent window slots position {position} is negative"
        );
        unsafe {
            stream
                .launch_builder(&self.window_slots)
                .arg(&slots.0.ptr)
                .arg(&position)
                .arg(&i32::try_from(window)?)
                .arg(&sequence)
                .launch(crate::backend::cuda::ops::common::flat(window as usize))?;
        }
        Ok(())
    }

    /// Block-diagonal group projection of the quantized attention output:
    /// group `g` of each row is projected by weight rows `[g*rank, (g+1)*rank)`
    /// with one E8M0 scale per 32x32 weight block. EXACT uses integer block
    /// products, FP64 outer accumulation and direct BF16 rounding.
    pub fn group_project<const EXACT: bool>(
        &self,
        stream: &Arc<CudaStream>,
        act_codes: Tensor<u8, 3>,
        act_scales: Tensor<u8, 3>,
        w_codes: Tensor<u8, 2>,
        w_scales: Tensor<u8, 2>,
        out: &mut TensorMut<bf16, 2>,
    ) -> Result<()> {
        validate_group_project(&act_codes, &act_scales, &w_codes, &w_scales, &out.0)?;
        let rows = act_codes.shape[0];
        let groups = act_codes.shape[1];
        let rank_rows = w_codes.shape[0];
        let rank = (rank_rows / groups) as usize;
        let width = act_codes.shape[2];
        let warps = rows as usize * rank_rows as usize;
        let (kernel, fault) = if EXACT {
            (&self.exact_group_project, &self.exact_fp16_fault)
        } else {
            (&self.group_project, &self.fp16_fault)
        };
        run_fp16_fault(fault, stream, || unsafe {
            stream
                .launch_builder(kernel)
                .arg(&act_codes.ptr)
                .arg(&act_scales.ptr)
                .arg(&w_codes.ptr)
                .arg(&w_scales.ptr)
                .arg(&out.0.ptr)
                .arg(&i32::try_from(rows)?)
                .arg(&i32::try_from(groups)?)
                .arg(&i32::try_from(rank)?)
                .arg(&i32::try_from(width)?)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(warps.div_ceil(8))?, 1, 1),
                    block_dim: (LWA_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(in crate::backend::cuda) mod certificate;
