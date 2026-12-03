//! Latent window attention: batch-1 decode over the per-layer ring of FP8
//! latent K rows with one attention sink per head
//! (kernels/latent_window_attention.cu). Semantics per the DeepSeek-V4.1-Flash
//! model definition (publisher inference/model.py Attention.forward,
//! _window_kv and get_window_topk_idxs): the visible window is the ring in
//! oldest-first order, the sink enters the softmax denominator only, the value
//! is the K content itself, and the output tail gets the inverse RoPE.
//! The same module stages the ring and the attention output: the ring write
//! (per-32 E4M3/E8M0 quantization placed at the position's slot), the visible
//! slot list, the adjacent-pair rotary on the tail, and the block-diagonal
//! wo_a group projection of the quantized attention output.
use crate::backend::cuda::contracts::{Position, Tensor, TensorMut, dense_layout, no_overlap};
use crate::backend::cuda::cubin;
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
    pub sequence: crate::backend::cuda::contracts::SeqRef,
    pub ratio: u32,
}

pub(crate) struct IndexedAttentionPlan {
    kernel: CudaFunction,
    inputs: IndexedInputs,
    output: Tensor<bf16, 2>,
    shape: [i32; 8],
    scale: f32,
    grid: LaunchConfig,
}

impl IndexedAttentionPlan {
    pub(crate) fn new(
        kernel: &CudaFunction,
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
                crate::backend::cuda::contracts::spans_disjoint(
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
        })
    }

    pub(crate) fn run(&self, stream: &Arc<CudaStream>) -> Result<()> {
        let v = self.inputs;
        unsafe {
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
        }
        Ok(())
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
    pub seq: crate::backend::cuda::contracts::SeqRef,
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
}

impl LatentWindowAttention {
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = cubin::module(ctx, "latent_window_attention")?;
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
            exact_group_project: cubin::module(ctx, "fp8_linear")?
                .load_function("fp8_block_grouped_e8m0_32_exact")?,
        })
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
        unsafe {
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
        }
        Ok(())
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
                    crate::backend::cuda::contracts::spans_disjoint(addr, bytes, other, count)?,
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
        unsafe {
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
        sequence: crate::backend::cuda::contracts::SeqRef,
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
                .launch(super::ops::flat(window + rows))?;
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
                .launch(crate::backend::cuda::ops::flat(window as usize))?;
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
        let kernel = if EXACT {
            &self.exact_group_project
        } else {
            &self.group_project
        };
        unsafe {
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
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cuda::Device;
    use crate::backend::cuda::moe::testing;
    use crate::fp8::decode_e4m3;
    use anyhow::ensure;
    use half::bf16;
    use std::mem::size_of;

    const HEADS: usize = 64;
    const HEAD_DIM: usize = 512;
    const WINDOW: usize = 128;
    const ROPE_TAIL: usize = 64;

    /// BF16 ULP distance of two outputs; 1 is the accepted BF16 rounding step.
    const OUTPUT_ULP_TOL: u32 = 1;
    /// FP32-vs-FP64 output difference for |q| <= 1 and |k| <= 0.5: the 512-term
    /// dot over 12 rounding levels gives 12*2^-24*256 = 1.8e-4, times the
    /// 512^-0.5 score scale 8.1e-6, times three softmax-weight terms 1.2e-5,
    /// plus the 128-term weighted sum 3.8e-6: 1.6e-5 < 3e-5.
    const OUTPUT_ABS_TOL: f64 = 3e-5;

    /// Golden-ratio stride: the phase sequence never repeats.
    fn pattern(seed: usize, phase: f64) -> f64 {
        (seed as f64 * 0.6180339887498949 + phase).sin() * 0.75
    }

    /// E4M3 codes of the fixture, including the subnormal range.
    const CODES: [u8; 23] = [
        0x00, 0x01, 0x07, 0x08, 0x0c, 0x38, 0x3c, 0x44, 0x7e, 0x7d, 0xfe, 0x80, 0x2e, 0x50, 0x68,
        0x71, 0x04, 0x10, 0x20, 0x30, 0x48, 0x58, 0x6c,
    ];

    /// E8M0FN scale: the value is 2^(code - 127); 0xff is NaN.
    fn e8m0_value(code: u8) -> f64 {
        if code == 0xff {
            return f64::NAN;
        }
        let exponent = i64::from(code) - 127;
        f64::from_bits(((exponent + 1023) as u64) << 52)
    }

    /// One call of the op.
    #[derive(Clone, Debug)]
    struct Fixture {
        head_dim: usize,
        nblocks: usize,
        q: Vec<bf16>,
        codes: Vec<u8>,
        scales: Vec<u8>,
        slot_ids: Vec<i32>,
        sink: Vec<f32>,
        inv_rotary: Vec<f32>,
    }

    impl Fixture {
        /// Dequantized ring value of one code.
        fn value(&self, row: usize, dim: usize) -> f64 {
            let code = self.codes[row * self.head_dim + dim];
            let scale = self.scales[row * self.nblocks + dim / 32];
            f64::from(decode_e4m3(code)) * e8m0_value(scale)
        }
    }

    /// Fixture whose strides are coprime with the shape strides in play.
    fn fixture(heads: usize, head_dim: usize, window: usize, slots: usize, seed: usize) -> Fixture {
        let nblocks = head_dim / 32;
        let q: Vec<bf16> = (0..heads * head_dim)
            .map(|i| bf16::from_f32(pattern(seed + i, 0.11) as f32))
            .collect();
        let codes: Vec<u8> = (0..window * head_dim)
            .map(|i| CODES[(i / head_dim * 29 + i % head_dim * 7 + seed) % CODES.len()])
            .collect();
        let scales: Vec<u8> = (0..window * nblocks)
            .map(|i| 115 + ((i / nblocks * 5 + i % nblocks * 7 + seed) % 3) as u8)
            .collect();
        // The ring of a decode step at position 300 holds 128 valid slots; the
        // visible order is oldest first (model definition, get_window_topk_idxs).
        let oldest = 300 % window + 1;
        let slot_ids: Vec<i32> = (0..slots).map(|i| ((oldest + i) % window) as i32).collect();
        let sink: Vec<f32> = (0..heads)
            .map(|h| (pattern(seed + h * 13, 2.7) * 2.0) as f32)
            .collect();
        let inv_rotary: Vec<f32> = (0..ROPE_TAIL)
            .map(|i| {
                let angle = -((i / 2) as f64) * 0.37 - 0.11;
                if i % 2 == 0 {
                    angle.cos() as f32
                } else {
                    angle.sin() as f32
                }
            })
            .collect();
        let fixture = Fixture {
            head_dim,
            nblocks,
            q,
            codes,
            scales,
            slot_ids,
            sink,
            inv_rotary,
        };
        // The frozen output tolerance assumes these magnitudes.
        for slot in 0..window {
            for dim in 0..head_dim {
                let value = fixture.value(slot, dim);
                assert!(
                    value.abs() <= 0.5,
                    "latent window attention fixture value {value} exceeds 0.5"
                );
            }
        }
        fixture
    }

    /// FP64 reference of the latent window attention.
    struct Oracle {
        heads: usize,
        head_dim: usize,
        slots: usize,
        rope_tail: usize,
        scale: f64,
    }

    impl Oracle {
        fn new(heads: usize, head_dim: usize, slots: usize, rope_tail: usize) -> Self {
            Self {
                heads,
                head_dim,
                slots,
                rope_tail,
                scale: (head_dim as f64).powf(-0.5),
            }
        }

        // 2026-10-29: the oracle includes blocked BF16 P and pre-rotary BF16 stores; limits are unchanged.
        fn forward_f64(&self, fx: &Fixture, round_stores: bool) -> Vec<f64> {
            let mut out = vec![0.0f64; self.heads * self.head_dim];
            for head in 0..self.heads {
                let q: Vec<f64> = (0..self.head_dim)
                    .map(|d| f64::from(fx.q[head * self.head_dim + d].to_f32()))
                    .collect();
                let mut scores = Vec::with_capacity(self.slots);
                for s in 0..self.slots {
                    let row = fx.slot_ids[s] as usize;
                    let mut dot = 0.0f64;
                    for (d, qv) in q.iter().enumerate() {
                        dot += qv * fx.value(row, d);
                    }
                    scores.push(dot * self.scale);
                }
                let mut maximum = f64::NEG_INFINITY;
                let mut denom = 0.0;
                let mut acc = vec![0.0f64; self.head_dim];
                for (block, values) in scores.chunks(64).enumerate() {
                    let next = values.iter().copied().fold(maximum, f64::max);
                    let rescale = (maximum - next).exp();
                    denom *= rescale;
                    for a in &mut acc {
                        *a *= rescale;
                    }
                    let mut block_sum = 0.0;
                    for (offset, score) in values.iter().enumerate() {
                        let row = fx.slot_ids[block * 64 + offset] as usize;
                        let probability = (score - next).exp();
                        block_sum += probability;
                        let stored = if round_stores {
                            f64::from(bf16::from_f32(probability as f32).to_f32())
                        } else {
                            probability
                        };
                        for (d, a) in acc.iter_mut().enumerate() {
                            *a += stored * fx.value(row, d);
                        }
                    }
                    denom += block_sum;
                    maximum = next;
                }
                denom += (f64::from(fx.sink[head]) - maximum).exp();
                for a in &mut acc {
                    *a /= denom;
                    if round_stores {
                        *a = f64::from(bf16::from_f32(*a as f32).to_f32());
                    }
                }
                let tail = self.head_dim - self.rope_tail;
                for i in 0..self.rope_tail / 2 {
                    let c = f64::from(fx.inv_rotary[2 * i]);
                    let sn = f64::from(fx.inv_rotary[2 * i + 1]);
                    let a = acc[tail + 2 * i];
                    let b = acc[tail + 2 * i + 1];
                    acc[tail + 2 * i] = a * c - b * sn;
                    acc[tail + 2 * i + 1] = a * sn + b * c;
                }
                out[head * self.head_dim..(head + 1) * self.head_dim].copy_from_slice(&acc);
            }
            out
        }

        /// BF16 output of the op.
        fn forward(&self, fx: &Fixture) -> Vec<bf16> {
            self.forward_f64(fx, true)
                .iter()
                .map(|value| bf16::from_f32(*value as f32))
                .collect()
        }
    }

    /// Tensor view over host-side storage, for the validation test.
    fn fake<T: Copy, const R: usize>(shape: [u32; R], ptr: u64) -> Tensor<T, R> {
        let (stride, count) = dense_layout(shape).expect("dense layout");
        unsafe {
            Tensor::new(ptr, shape, stride, count * size_of::<T>() as u64).expect("fake tensor")
        }
    }

    #[test]
    fn lwa_codec_decodes_e4m3_times_e8m0() {
        // E4M3 value = 2^(e-7)*(1+m/8) for e > 0, m/512 for e == 0.
        let cases = [
            (0x00u8, 127u8, 0.0f64),
            (0x01, 127, 1.0 / 512.0),
            (0x07, 127, 7.0 / 512.0),
            (0x04, 127, 4.0 / 512.0),
            (0x08, 127, 1.0 / 64.0),
            (0x0c, 127, 1.5 / 64.0),
            (0x38, 127, 1.0),
            (0x3c, 127, 1.5),
            (0x44, 127, 3.0),
            (0x7e, 127, 448.0),
            (0x7d, 127, 416.0),
            (0xfe, 127, -448.0),
            (0x80, 127, 0.0),
            (0x30, 127, 0.5),
            (0x38, 117, 1.0 / 1024.0),
            (0x7e, 117, 448.0 / 1024.0),
            (0x01, 137, 1024.0 / 512.0),
            (0x38, 137, 1024.0),
        ];
        for (code, scale, want) in cases {
            let got = f64::from(decode_e4m3(code)) * e8m0_value(scale);
            assert_eq!(
                got, want,
                "latent window attention codec code {code:#04x} scale {scale} gave {got} != {want}"
            );
        }
        // The E8M0 scale is an exact power of two.
        assert_eq!(e8m0_value(127), 1.0);
        assert_eq!(e8m0_value(117), 2.0f64.powi(-10));
        assert_eq!(e8m0_value(137), 1024.0);
        assert!(e8m0_value(0xff).is_nan());
    }

    #[test]
    fn lwa_validation_names_every_failed_extent() {
        let q = fake::<bf16, 2>([HEADS as u32, HEAD_DIM as u32], 0x1000);
        let codes = fake::<u8, 2>([WINDOW as u32, HEAD_DIM as u32], 0x2000);
        let scales = fake::<u8, 2>([WINDOW as u32, (HEAD_DIM / 32) as u32], 0x3000);
        let ids = fake::<i32, 1>([64], 0x4000);
        let sink = fake::<f32, 1>([HEADS as u32], 0x5000);
        let rotary = fake::<f32, 1>([ROPE_TAIL as u32], 0x6000);
        let out = fake::<bf16, 2>([HEADS as u32, HEAD_DIM as u32], 0x7000);
        let inputs = LwaInputs {
            q,
            k_codes: codes,
            k_scales: scales,
            slot_ids: ids,
            sink,
            inv_rotary: rotary,
        };
        validate(inputs, &out).expect("valid latent window attention extents");
        let check = |error: Result<LwaDims>, expected: &str| {
            let error = error
                .expect_err("latent window attention validation accepted a bad extent")
                .to_string();
            assert!(
                error.contains(expected),
                "latent window attention validation error {error:?} does not name {expected}"
            );
        };
        let mut bad = inputs;
        bad.k_codes = fake::<u8, 2>([WINDOW as u32, (HEAD_DIM / 32) as u32], 0x2000);
        check(validate(bad, &out), "k_codes shape");
        let mut bad = inputs;
        bad.k_scales = fake::<u8, 2>([WINDOW as u32, (HEAD_DIM / 64) as u32], 0x3000);
        check(validate(bad, &out), "k_scales shape");
        let mut bad = inputs;
        bad.slot_ids = fake::<i32, 1>([WINDOW as u32 + 1], 0x4000);
        check(validate(bad, &out), "slots");
        let mut bad = inputs;
        bad.sink = fake::<f32, 1>([HEADS as u32 + 1], 0x5000);
        check(validate(bad, &out), "sink len");
        let mut bad = inputs;
        bad.inv_rotary = fake::<f32, 1>([ROPE_TAIL as u32 + 1], 0x6000);
        check(validate(bad, &out), "rope_tail");
        let bad_out = fake::<bf16, 2>([HEADS as u32, HEAD_DIM as u32 + 32], 0x7000);
        check(validate(inputs, &bad_out), "out shape");
    }

    #[test]
    fn lwa_ring_write_validation_names_every_failed_extent() {
        let kv = fake::<bf16, 2>([3, HEAD_DIM as u32], 0x1000);
        let codes = fake::<u8, 2>([WINDOW as u32, HEAD_DIM as u32], 0x2000);
        let scales = fake::<u8, 2>(
            [WINDOW as u32, (HEAD_DIM / 32) as u32],
            codes.ptr + codes.span_bytes,
        );
        let overlapping = fake::<u8, 2>(scales.shape, scales.ptr - 16);
        assert!(validate_ring_write(&kv, 131, &codes, &overlapping).is_err());
        validate_ring_write(&kv, 131, &codes, &scales).expect("valid latent ring write extents");
        let check = |error: Result<()>, expected: &str| {
            let error = error
                .expect_err("latent ring write validation accepted a bad extent")
                .to_string();
            assert!(
                error.contains(expected),
                "latent ring write validation error {error:?} does not name {expected}"
            );
        };
        check(
            validate_ring_write(
                &fake::<bf16, 2>([3, HEAD_DIM as u32 - 16], 0x1000),
                131,
                &codes,
                &scales,
            ),
            "must be a multiple of 32",
        );
        check(
            validate_ring_write(
                &kv,
                131,
                &fake::<u8, 2>([WINDOW as u32, (HEAD_DIM / 32) as u32], 0x2000),
                &scales,
            ),
            "codes shape",
        );
        check(
            validate_ring_write(
                &kv,
                131,
                &codes,
                &fake::<u8, 2>([WINDOW as u32, (HEAD_DIM / 64) as u32], 0x3000),
            ),
            "scales shape",
        );
        check(validate_ring_write(&kv, -1, &codes, &scales), "position");
        validate_ring_write(
            &fake::<bf16, 2>([WINDOW as u32, HEAD_DIM as u32], 0x100000),
            131,
            &codes,
            &scales,
        )
        .expect("a full-window latent ring write is valid");
        check(
            validate_ring_write(
                &fake::<bf16, 2>([WINDOW as u32 + 1, HEAD_DIM as u32], 0x100000),
                131,
                &codes,
                &scales,
            ),
            "exceed the 128-slot window",
        );
    }

    #[test]
    fn lwa_group_project_validation_names_every_failed_extent() {
        const GROUPS: usize = 8;
        const RANK: usize = 1024;
        const WIDTH: usize = 4096;
        let act_codes = fake::<u8, 3>([3, GROUPS as u32, WIDTH as u32], 0x100000);
        let act_scales = fake::<u8, 3>([3, GROUPS as u32, (WIDTH / 32) as u32], 0x200000);
        let w_codes = fake::<u8, 2>([(GROUPS * RANK) as u32, WIDTH as u32], 0x300000);
        let w_scales = fake::<u8, 2>([(GROUPS * RANK / 32) as u32, (WIDTH / 32) as u32], 0x400000);
        let out = fake::<bf16, 2>([3, (GROUPS * RANK) as u32], 0x8000000);
        validate_group_project(&act_codes, &act_scales, &w_codes, &w_scales, &out)
            .expect("valid latent group project extents");
        let check = |error: Result<()>, expected: &str| {
            let error = error
                .expect_err("latent group project validation accepted a bad extent")
                .to_string();
            assert!(
                error.contains(expected),
                "latent group project validation error {error:?} does not name {expected}"
            );
        };
        check(
            validate_group_project(
                &act_codes,
                &act_scales,
                &fake::<u8, 2>([(GROUPS * RANK + 8) as u32, WIDTH as u32], 0x300000),
                &fake::<u8, 2>(
                    [((GROUPS * RANK + 8) / 32) as u32, (WIDTH / 32) as u32],
                    0x400000,
                ),
                &fake::<bf16, 2>([3, (GROUPS * RANK + 8) as u32], 0x8000000),
            ),
            "rank",
        );
        check(
            validate_group_project(
                &act_codes,
                &fake::<u8, 3>([3, GROUPS as u32, (WIDTH / 64) as u32], 0x200000),
                &w_codes,
                &w_scales,
                &out,
            ),
            "act scales shape",
        );
        check(
            validate_group_project(
                &act_codes,
                &act_scales,
                &fake::<u8, 2>([(GROUPS * RANK) as u32, WIDTH as u32 + 32], 0x300000),
                &w_scales,
                &out,
            ),
            "weight codes width",
        );
        check(
            validate_group_project(
                &act_codes,
                &act_scales,
                &w_codes,
                &fake::<u8, 2>(
                    [(GROUPS * RANK / 32) as u32 + 1, (WIDTH / 32) as u32],
                    0x400000,
                ),
                &out,
            ),
            "weight scales shape",
        );
        check(
            validate_group_project(
                &act_codes,
                &act_scales,
                &w_codes,
                &w_scales,
                &fake::<bf16, 2>([3, (GROUPS * RANK - 32) as u32], 0x8000000),
            ),
            "out shape",
        );
    }

    #[test]
    fn lwa_sink_enters_the_softmax_denominator() {
        let fx = fixture(4, 64, 16, 8, 3);
        let oracle = Oracle::new(4, 64, 8, 16);
        let with_sink = oracle.forward(&fx);
        let mut zero_sink = fx.clone();
        zero_sink.sink = vec![0.0; fx.sink.len()];
        let without_sink = oracle.forward(&zero_sink);
        assert_ne!(
            with_sink, without_sink,
            "latent window attention sink control escaped"
        );
        // Before the BF16 stores, the sink scales each head by one denominator factor.
        let raw_with = oracle.forward_f64(&fx, false);
        let raw_without = oracle.forward_f64(&zero_sink, false);
        for head in 0..4 {
            let start = head * 64;
            let peak = (start..start + 64)
                .max_by(|a, b| raw_without[*a].abs().total_cmp(&raw_without[*b].abs()))
                .expect("non-empty head");
            let factor = raw_with[peak] / raw_without[peak];
            assert!(
                factor.is_finite() && factor != 0.0,
                "latent window attention sink factor {factor} is degenerate"
            );
            for d in start..start + 64 {
                let want = factor * raw_without[d];
                assert!(
                    (raw_with[d] - want).abs() <= 1e-9 * raw_without[peak].abs().max(1e-6),
                    "latent window attention sink is not a denominator factor at dim {d}: {} != {want}",
                    raw_with[d]
                );
            }
        }
    }

    #[test]
    fn lwa_wrong_slot_exclusion_changes_the_output() {
        let fx = fixture(4, 64, 16, 8, 5);
        let oracle = Oracle::new(4, 64, 8, 16);
        let straight = oracle.forward(&fx);
        let mut excluded = fx.clone();
        let last = excluded.slot_ids.len() - 1;
        excluded.slot_ids[last] = excluded.slot_ids[0];
        let wrong = oracle.forward(&excluded);
        assert_ne!(
            straight, wrong,
            "latent window attention slot exclusion control escaped"
        );
    }

    #[test]
    fn lwa_wrong_scale_order_changes_the_output() {
        let fx = fixture(4, 64, 16, 8, 9);
        let oracle = Oracle::new(4, 64, 8, 16);
        let straight = oracle.forward(&fx);
        let mut shifted = fx.clone();
        for row in 0..16 {
            for block in 0..shifted.nblocks {
                let from = row * shifted.nblocks + (block + 1) % shifted.nblocks;
                let to = row * shifted.nblocks + block;
                shifted.scales[to] = fx.scales[from];
            }
        }
        let wrong = oracle.forward(&shifted);
        assert_ne!(
            straight, wrong,
            "latent window attention scale order control escaped"
        );
    }

    #[test]
    fn lwa_inverse_rope_changes_only_the_output_tail() {
        let fx = fixture(4, 64, 16, 8, 13);
        let oracle = Oracle::new(4, 64, 8, 16);
        let rotated = oracle.forward(&fx);
        let mut identity = fx.clone();
        identity.inv_rotary = (0..ROPE_TAIL)
            .map(|i| if i % 2 == 0 { 1.0 } else { 0.0 })
            .collect();
        let straight = oracle.forward(&identity);
        assert_ne!(
            rotated, straight,
            "latent window attention inverse rope control escaped"
        );
        let tail = 64 - ROPE_TAIL;
        for head in 0..4 {
            for d in 0..tail {
                let index = head * 64 + d;
                assert_eq!(
                    rotated[index].to_bits(),
                    straight[index].to_bits(),
                    "latent window attention inverse rope changed dim {d} of head {head} outside the tail"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires an admitted GPU"]
    fn causal_prefill_matches_chronological_decode() -> Result<()> {
        use crate::backend::cuda::contracts::{SeqRef, view};
        use crate::backend::gpu::CudaSlice;
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let device = Device::new(0)?;
        let s = &device.stream;
        let ops = LatentWindowAttention::new(&device.ctx)?;
        let (h, d, w, t) = (HEADS, HEAD_DIM, WINDOW, ROPE_TAIL);
        let fx = fixture(h, d, w, w, 419);
        let sink = s.clone_htod(&fx.sink)?;
        for (prefix, rows) in [(0, 3), (127, 16), (128, 3), (129, 7)] {
            let meta = s.clone_htod(&[
                prefix as i32,
                rows as i32,
                (prefix + rows) as i32,
                640,
                1,
                0,
                0,
                0,
            ])?;
            let seq = SeqRef {
                ptr: view(&meta, s, 0, [8], [1])?.ptr,
            };
            let q = s.clone_htod(
                &(0..rows * h * d)
                    .map(|i| bf16::from_f64(pattern(i + 97, 0.4)))
                    .collect::<Vec<_>>(),
            )?;
            let mut kv_data = (0..rows * d)
                .map(|i| bf16::from_f64(pattern(i + 741, 0.3)))
                .collect::<Vec<_>>();
            let mut kv = s.clone_htod(&kv_data)?;
            let rot = s.clone_htod(
                &(0..rows * t)
                    .map(|i| {
                        let a = (i / 2 + 11) as f32 * 0.03;
                        if i % 2 == 0 { a.cos() } else { a.sin() }
                    })
                    .collect::<Vec<_>>(),
            )?;
            let mut ring = s.clone_htod(&fx.codes)?;
            let mut rs = s.clone_htod(&fx.scales)?;
            let chunk = testing::zeros::<u8>(s, rows * d)?;
            let scales = testing::zeros::<u8>(s, rows * d / 32)?;
            let slots = testing::zeros::<i32>(s, w)?;
            let out = testing::zeros::<bf16>(s, rows * h * d)?;
            let bank = |buf: &CudaSlice<u8>, n: usize, width: usize| -> Result<_> {
                Ok(TensorMut(view(
                    buf,
                    s,
                    0,
                    [n as u32, width as u32],
                    [width as u64, 1],
                )?))
            };
            let sk = view(&sink, s, 0, [h as u32], [1])?;
            for r in 0..rows {
                let pos = Position::Sequence {
                    meta: seq,
                    row: r as u32,
                };
                ops.ring_write(
                    s,
                    view(&kv, s, r * d, [1, d as u32], [d as u64, 1])?,
                    pos,
                    &mut bank(&ring, w, d)?,
                    &mut bank(&rs, w, d / 32)?,
                )?;
                let mut ids = TensorMut(view(&slots, s, 0, [w as u32], [1])?);
                ops.window_slots(s, &mut ids, pos)?;
                ops.run::<false>(
                    s,
                    LwaInputs {
                        q: view(&q, s, r * h * d, [h as u32, d as u32], [d as u64, 1])?,
                        k_codes: bank(&ring, w, d)?.0,
                        k_scales: bank(&rs, w, d / 32)?.0,
                        slot_ids: ids.0,
                        sink: sk,
                        inv_rotary: view(&rot, s, r * t, [t as u32], [1])?,
                    },
                    &mut TensorMut(view(
                        &out,
                        s,
                        r * h * d,
                        [h as u32, d as u32],
                        [d as u64, 1],
                    )?),
                    0,
                    pos,
                )?;
            }
            let reference = s.clone_dtoh(&out)?;
            ensure!(
                reference.iter().all(|v| v.is_finite()),
                "nonfinite scalar reference"
            );
            let bits = |v: Vec<bf16>| v.into_iter().map(|word| word.to_bits()).collect::<Vec<_>>();
            let reference = bits(reference);
            let final_codes = s.clone_dtoh(&ring)?;
            let final_scales = s.clone_dtoh(&rs)?;
            let shape = [rows as u32, h as u32, d as u32];
            let stride = [(h * d) as u64, d as u64, 1];
            let call = || -> Result<CausalWindow> {
                Ok(CausalWindow {
                    q: view(&q, s, 0, shape, stride)?,
                    kv: view(&kv, s, 0, [rows as u32, d as u32], [d as u64, 1])?,
                    rotary: view(&rot, s, 0, [rows as u32, t as u32], [t as u64, 1])?,
                    sink: sk,
                    ring: bank(&ring, w, d)?,
                    ring_scales: bank(&rs, w, d / 32)?,
                    chunk: bank(&chunk, rows, d)?,
                    scales: bank(&scales, rows, d / 32)?,
                    out: TensorMut(view(&out, s, 0, shape, stride)?),
                    seq,
                })
            };
            let eager = call()?;
            let captured = call()?;
            s.memcpy_htod(&fx.codes, &mut ring)?;
            s.memcpy_htod(&fx.scales, &mut rs)?;
            {
                #[cfg(feature = "cuda")]
                let _range =
                    crate::backend::cuda::profile::Range::new(true, c"window_prefill_three");
                ops.causal_window(s, eager)?;
            }
            ensure!(
                bits(s.clone_dtoh(&out)?) == reference
                    && s.clone_dtoh(&ring)? == final_codes
                    && s.clone_dtoh(&rs)? == final_scales,
                "causal eager output/ring differs at {prefix}"
            );
            let graph = testing::capture(s, || ops.causal_window(s, captured))?;
            for mutant in [false, true] {
                s.memcpy_htod(&fx.codes, &mut ring)?;
                s.memcpy_htod(&fx.scales, &mut rs)?;
                if mutant {
                    kv_data[(rows - 1) * d..].fill(bf16::from_f32(4.0));
                    s.memcpy_htod(&kv_data, &mut kv)?;
                }
                graph.launch()?;
                let got = bits(s.clone_dtoh(&out)?);
                let last = (rows - 1) * h * d;
                ensure!(
                    got[..last] == reference[..last]
                        && (got[last..] != reference[last..]) == mutant,
                    "causal replay/future control differs at {prefix}"
                );
                if !mutant {
                    ensure!(
                        s.clone_dtoh(&ring)? == final_codes && s.clone_dtoh(&rs)? == final_scales,
                        "replayed ring differs"
                    );
                }
            }
        }
        println!(
            "CAUSAL_PREFILL_PASS prefixes=0,127,128,129 output_ring_word_diffs=0 future_control=4"
        );
        Ok(())
    }

    fn live_position_replay(device: &Device, latent: &LatentWindowAttention) -> Result<()> {
        let s = &device.stream;
        let rope = crate::backend::cuda::ops::Ops::new(&device.ctx)?;
        let mut input = testing::zeros::<bf16>(s, HEAD_DIM)?;
        let query = s.clone_htod(
            &(0..HEADS * HEAD_DIM)
                .map(|i| bf16::from_f64(pattern(i + 719, 0.61)))
                .collect::<Vec<_>>(),
        )?;
        let sink = s.clone_htod(
            &(0..HEADS)
                .map(|i| pattern(i + 337, 0.43) as f32)
                .collect::<Vec<_>>(),
        )?;
        let attention = (0..2)
            .map(|_| testing::zeros::<bf16>(s, HEADS * HEAD_DIM))
            .collect::<Result<Vec<_>>>()?;
        let mut metadata = s.clone_htod(&[127i32, 1, 128, 640, 1, 0, 0, 0])?;
        let frequency = s.clone_htod(
            &(0..ROPE_TAIL / 2)
                .map(|i| (i as f32 + 1.0).recip())
                .collect::<Vec<_>>(),
        )?;
        let buffers = (0..2)
            .map(|_| -> Result<_> {
                Ok((
                    testing::zeros::<u8>(s, WINDOW * HEAD_DIM)?,
                    testing::zeros::<u8>(s, WINDOW * (HEAD_DIM / 32))?,
                    testing::zeros::<i32>(s, WINDOW)?,
                    testing::zeros::<f32>(s, ROPE_TAIL)?,
                    testing::zeros::<f32>(s, ROPE_TAIL)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let sequence = crate::backend::cuda::contracts::SeqRef {
            ptr: testing::view(&metadata, s, [8], [1])?.ptr,
        };
        device.finish_upload()?;
        let input_view = testing::view(&input, s, [1, HEAD_DIM as u32], [HEAD_DIM as u64, 1])?;
        let execute = |arm: usize, position: Position| -> Result<()> {
            let (codes, scales, slots, forward, inverse) = &buffers[arm];
            latent.ring_write(
                s,
                input_view,
                position,
                &mut testing::mut_view(
                    codes,
                    s,
                    [WINDOW as u32, HEAD_DIM as u32],
                    [HEAD_DIM as u64, 1],
                )?,
                &mut testing::mut_view(
                    scales,
                    s,
                    [WINDOW as u32, (HEAD_DIM / 32) as u32],
                    [(HEAD_DIM / 32) as u64, 1],
                )?,
            )?;
            latent.window_slots(
                s,
                &mut testing::mut_view(slots, s, [WINDOW as u32], [1])?,
                position,
            )?;
            rope.rope_pair_rows(
                s,
                testing::view(&frequency, s, [(ROPE_TAIL / 2) as u32], [1])?,
                position,
                1,
                &mut testing::mut_view(forward, s, [1, ROPE_TAIL as u32], [ROPE_TAIL as u64, 1])?,
                &mut testing::mut_view(inverse, s, [1, ROPE_TAIL as u32], [ROPE_TAIL as u64, 1])?,
            )?;
            latent.run::<false>(
                s,
                LwaInputs {
                    q: testing::view(
                        &query,
                        s,
                        [HEADS as u32, HEAD_DIM as u32],
                        [HEAD_DIM as u64, 1],
                    )?,
                    k_codes: testing::view(
                        codes,
                        s,
                        [WINDOW as u32, HEAD_DIM as u32],
                        [HEAD_DIM as u64, 1],
                    )?,
                    k_scales: testing::view(
                        scales,
                        s,
                        [WINDOW as u32, (HEAD_DIM / 32) as u32],
                        [(HEAD_DIM / 32) as u64, 1],
                    )?,
                    slot_ids: testing::view(slots, s, [WINDOW as u32], [1])?,
                    sink: testing::view(&sink, s, [HEADS as u32], [1])?,
                    inv_rotary: testing::view(inverse, s, [ROPE_TAIL as u32], [1])?,
                },
                &mut testing::mut_view(
                    &attention[arm],
                    s,
                    [HEADS as u32, HEAD_DIM as u32],
                    [HEAD_DIM as u64, 1],
                )?,
                0,
                position,
            )
        };
        let graph = testing::capture(s, || {
            execute(
                1,
                Position::Sequence {
                    meta: sequence,
                    row: 0,
                },
            )
        })?;
        let attention_bits = |arm: usize| -> Result<Vec<u16>> {
            let values = s.clone_dtoh(&attention[arm])?;
            ensure!(
                values.iter().all(|v| v.is_finite()),
                "Runner FAIL live-position attention non-finite"
            );
            Ok(values.iter().map(|v| v.to_bits()).collect())
        };
        for position in [0, 1, 63, 64, 126, 127, 128, 129, 511, 512, 598] {
            let values: Vec<_> = (0..HEAD_DIM)
                .map(|i| bf16::from_f64(pattern(i + 509 * position as usize, 0.37)))
                .collect();
            s.memcpy_htod(&values, &mut input)?;
            s.memcpy_htod(&[position, 1, position + 1, 640, 1, 0, 0, 0], &mut metadata)?;
            execute(0, Position::Fixed(position))?;
            graph.launch()?;
            let (a, b) = (&buffers[0], &buffers[1]);
            ensure!(
                s.clone_dtoh(&a.0)? == s.clone_dtoh(&b.0)?
                    && s.clone_dtoh(&a.1)? == s.clone_dtoh(&b.1)?,
                "graph ring position {position}"
            );
            ensure!(
                s.clone_dtoh(&a.2)? == s.clone_dtoh(&b.2)?,
                "graph window indices position {position}"
            );
            for (a, b) in [(&a.3, &b.3), (&a.4, &b.4)] {
                ensure!(
                    s.clone_dtoh(a)?
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(s.clone_dtoh(b)?.iter().map(|v| v.to_bits())),
                    "graph rotary position {position}"
                );
            }
            ensure!(
                attention_bits(0)? == attention_bits(1)?,
                "graph attention position {position}"
            );
            println!(
                "LIVE_POSITION_GRAPH position={position} ring_bits=0 window_bits=0 rotary_bits=0 attention_bits=0"
            );
        }
        s.memcpy_htod(&[128, 1, 129, 640, 1, 0, 0, 0], &mut metadata)?;
        execute(0, Position::Fixed(128))?;
        graph.launch()?;
        ensure!(
            s.clone_dtoh(&buffers[0].0)? == s.clone_dtoh(&buffers[1].0)?
                && s.clone_dtoh(&buffers[0].3)? == s.clone_dtoh(&buffers[1].3)?
                && attention_bits(0)? == attention_bits(1)?,
            "first-wrap control baseline differs"
        );
        s.memcpy_htod(&[127, 1, 128, 640, 1, 0, 0, 0], &mut metadata)?;
        graph.launch()?;
        ensure!(
            s.clone_dtoh(&buffers[0].0)? != s.clone_dtoh(&buffers[1].0)?
                && s.clone_dtoh(&buffers[0].3)? != s.clone_dtoh(&buffers[1].3)?
                && attention_bits(0)? != attention_bits(1)?,
            "stale graph position discriminator escaped"
        );
        println!(
            "PASS LIVE_POSITION_GRAPH cases=11 stale_position_detected=true expected_position=128 stale_position=127"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires coordinator-granted GPU window; FF_Q38_GPU_WINDOW=granted"]
    fn latent_window_attention_matches_oracle() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let device = Device::new(0)?;
        let s = &device.stream;
        let ops = LatentWindowAttention::new(&device.ctx)?;
        live_position_replay(&device, &ops)?;
        let mut omitted_store_controls = 0;
        for &slots in &[1usize, 64, 128] {
            let fx = fixture(HEADS, HEAD_DIM, WINDOW, slots, 7);
            let oracle = Oracle::new(HEADS, HEAD_DIM, slots, ROPE_TAIL);
            let expected = oracle.forward(&fx);
            let omitted: Vec<_> = oracle
                .forward_f64(&fx, false)
                .into_iter()
                .map(|value| bf16::from_f32(value as f32))
                .collect();
            let qb = testing::upload_device(&device, fx.q.clone())?;
            let cb = testing::upload_device(&device, fx.codes.clone())?;
            let sb = testing::upload_device(&device, fx.scales.clone())?;
            let idb = testing::upload_device(&device, fx.slot_ids.clone())?;
            let skb = testing::upload_device(&device, fx.sink.clone())?;
            let rb = testing::upload_device(&device, fx.inv_rotary.clone())?;
            // Discriminating control: one visible slot replaced by the next ring
            // slot must change the output.
            let mut wrong_ids = fx.slot_ids.clone();
            let last = wrong_ids.len() - 1;
            wrong_ids[last] = (wrong_ids[last] + 1) % WINDOW as i32;
            let widb = testing::upload_device(&device, wrong_ids)?;
            device.finish_upload()?;
            let out = testing::zeros::<bf16>(s, HEADS * HEAD_DIM)?;
            let wrong_out = testing::zeros::<bf16>(s, HEADS * HEAD_DIM)?;
            let q = testing::view(
                &qb,
                s,
                [HEADS as u32, HEAD_DIM as u32],
                [HEAD_DIM as u64, 1],
            )?;
            let codes = testing::view(
                &cb,
                s,
                [WINDOW as u32, HEAD_DIM as u32],
                [HEAD_DIM as u64, 1],
            )?;
            let scales = testing::view(
                &sb,
                s,
                [WINDOW as u32, (HEAD_DIM / 32) as u32],
                [HEAD_DIM as u64 / 32, 1],
            )?;
            let ids = testing::view(&idb, s, [slots as u32], [1])?;
            let wrong_ids = testing::view(&widb, s, [slots as u32], [1])?;
            let sink = testing::view(&skb, s, [HEADS as u32], [1])?;
            let rotary = testing::view(&rb, s, [ROPE_TAIL as u32], [1])?;
            let mut out_view = testing::mut_view(
                &out,
                s,
                [HEADS as u32, HEAD_DIM as u32],
                [HEAD_DIM as u64, 1],
            )?;
            let mut wrong_view = testing::mut_view(
                &wrong_out,
                s,
                [HEADS as u32, HEAD_DIM as u32],
                [HEAD_DIM as u64, 1],
            )?;
            let inputs = LwaInputs {
                q,
                k_codes: codes,
                k_scales: scales,
                slot_ids: ids,
                sink,
                inv_rotary: rotary,
            };
            ops.run::<false>(
                s,
                inputs,
                &mut out_view,
                0,
                Position::Fixed(slots as i32 - 1),
            )?;
            let wrong_inputs = LwaInputs {
                slot_ids: wrong_ids,
                ..inputs
            };
            ops.run::<false>(
                s,
                wrong_inputs,
                &mut wrong_view,
                0,
                Position::Fixed(slots as i32 - 1),
            )?;
            s.synchronize()?;
            let host = s.clone_dtoh(&out)?;
            let wrong_host = s.clone_dtoh(&wrong_out)?;
            let mut metadata = testing::upload_device(
                &device,
                vec![slots as i32 - 1, 1, slots as i32, 256, 1, 0, 0, 0],
            )?;
            device.finish_upload()?;
            let sequence = crate::backend::cuda::contracts::SeqRef {
                ptr: testing::view(&metadata, s, [8], [1])?.ptr,
            };
            let graph = testing::capture(s, || {
                ops.run::<false>(
                    s,
                    inputs,
                    &mut out_view,
                    0,
                    Position::Sequence {
                        meta: sequence,
                        row: 0,
                    },
                )
            })?;
            for _ in 0..2 {
                graph.launch()?;
                ensure!(
                    s.clone_dtoh(&out)? == host,
                    "sequence graph attention bits differ slots={slots}"
                );
            }
            if slots > 1 {
                s.memcpy_htod(
                    &[slots as i32 - 2, 1, slots as i32 - 1, 256, 1, 0, 0, 0],
                    &mut metadata,
                )?;
                graph.launch()?;
                ensure!(
                    s.clone_dtoh(&out)? != host,
                    "stale sequence attention control escaped slots={slots}"
                );
            }
            for head in 0..HEADS {
                for d in 0..HEAD_DIM {
                    let got = host[head * HEAD_DIM + d];
                    let want = expected[head * HEAD_DIM + d];
                    let (distance, abs, _) = crate::verify::bf16_ulp_max(
                        &format!("latent.window.h{head}.d{d}"),
                        &[got],
                        &[want],
                        None,
                    )?;
                    let distance = u32::from(distance);
                    ensure!(
                        distance <= OUTPUT_ULP_TOL || abs <= OUTPUT_ABS_TOL,
                        "latent window attention head {head} dim {d} bf16 ulp distance {distance} abs {abs}"
                    );
                }
            }
            let mut omitted_store_mismatches = 0usize;
            for (index, (actual, mutant)) in host.iter().zip(&omitted).enumerate() {
                let (distance, abs, _) = crate::verify::bf16_ulp_max(
                    &format!("latent.window.omitted[{index}]"),
                    &[*actual],
                    &[*mutant],
                    None,
                )?;
                if u32::from(distance) > OUTPUT_ULP_TOL && abs > OUTPUT_ABS_TOL {
                    omitted_store_mismatches += 1;
                }
            }
            omitted_store_controls += omitted_store_mismatches;
            let mut caught = 0usize;
            for head in 0..HEADS {
                for d in 0..HEAD_DIM {
                    let got = host[head * HEAD_DIM + d];
                    let wrong = wrong_host[head * HEAD_DIM + d];
                    let (distance, abs, _) = crate::verify::bf16_ulp_max(
                        &format!("latent.window.wrong.h{head}.d{d}"),
                        &[got],
                        &[wrong],
                        None,
                    )?;
                    let distance = u32::from(distance);
                    if distance > OUTPUT_ULP_TOL && abs > OUTPUT_ABS_TOL {
                        caught += 1;
                    }
                }
            }
            ensure!(
                caught > 0,
                "latent window attention planted wrong slot exclusion was not caught (slots {slots})"
            );
            println!(
                "LATENT_WINDOW_ORACLE slots={slots} heads=64 width=512 ulp_limit=1 abs_limit=3e-5 wrong_slot_mismatches={caught} omitted_store_mismatches={omitted_store_mismatches}"
            );
        }
        ensure!(
            omitted_store_controls > 0,
            "latent window attention omitted BF16 stores control escaped"
        );
        println!(
            "PASS LATENT_WINDOW_ORACLE cases=3 fp64_reductions=true bf16_store_boundaries=true omitted_store_mismatches={omitted_store_controls}"
        );
        Ok(())
    }
}

#[cfg(test)]
#[path = "latent_attention_certificate.rs"]
pub(super) mod certificate;

#[cfg(test)]
mod indexed_tests {
    use super::*;
    use crate::backend::cuda::contracts::{SeqRef, view};
    use crate::backend::gpu::DevicePtr;
    use anyhow::Context;

    #[test]
    #[ignore = "requires a GPU window acknowledged by FF_DS41_GPU_WINDOW"]
    fn indexed_plans_share_the_context_function_gpu() -> Result<()> {
        ensure!(std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"));
        #[cfg(feature = "cuda")]
        let contexts = {
            let primary = CudaContext::new(0)?;
            let device = cudarc::driver::result::device::get(0)?;
            let mut raw = std::ptr::null_mut();
            let secondary = unsafe {
                cudarc::driver::sys::cuCtxCreate_v4(&mut raw, std::ptr::null_mut(), 0, device)
                    .result()?;
                match CudaContext::from_raw_context(0, device, raw) {
                    Ok(context) => context,
                    Err(error) => {
                        if cudarc::driver::result::ctx::get_current()? == Some(raw) {
                            cudarc::driver::sys::cuCtxDestroy_v2(raw).result()?;
                        }
                        return Err(error.into());
                    }
                }
            };
            [primary, secondary]
        };
        #[cfg(feature = "rocm")]
        let contexts = [CudaContext::new(0)?];
        for ctx in contexts {
            let s = ctx.new_stream()?;
            let ops = LatentWindowAttention::new(&ctx)?;
            let q = s.alloc_zeros::<bf16>(512)?;
            let mut raw = vec![0x38u8; 128 * 512];
            raw[512..1024].fill(0x40);
            let raw = s.clone_htod(&raw)?;
            let scales = s.clone_htod(&[127u8; 128 * 16])?;
            let slots = s.alloc_zeros::<i32>(128)?;
            let sink = s.alloc_zeros::<f32>(1)?;
            let inverse = s.clone_htod(&[1.0f32, 0.0])?;
            let packed = s.alloc_zeros::<u8>(256)?;
            let packed_scales = s.alloc_zeros::<u8>(32)?;
            let selected = s.clone_htod(&[-1i32; 1024])?;
            let count = s.clone_htod(&[1u32])?;
            let meta = s.clone_htod(&[0i32, 2, 2, 128, 1, 0, 0, 0])?;
            let output = s.clone_htod(&[bf16::NEG_ONE; 2 * 512 + 1])?;
            let inputs = IndexedInputs {
                window: LwaInputs {
                    q: view(&q, &s, 0, [1, 512], [512, 1])?,
                    k_codes: view(&raw, &s, 0, [128, 512], [512, 1])?,
                    k_scales: view(&scales, &s, 0, [128, 16], [16, 1])?,
                    slot_ids: view(&slots, &s, 0, [128], [1])?,
                    sink: view(&sink, &s, 0, [1], [1])?,
                    inv_rotary: view(&inverse, &s, 0, [2], [1])?,
                },
                packed: view(&packed, &s, 0, [1, 256], [256, 1])?,
                scales: view(&packed_scales, &s, 0, [1, 32], [32, 1])?,
                selected: view(&selected, &s, 0, [2, 512], [512, 1])?,
                committed: view(&count, &s, 0, [1], [1])?,
                sequence: SeqRef {
                    ptr: meta.device_ptr(&s).0,
                },
                ratio: 2,
            };
            let out = view(&output, &s, 0, [1, 512], [512, 1])?;
            for overlapping in [false, true] {
                let ptr = out.ptr + out.span_bytes - if overlapping { 16 } else { 0 };
                let mut altered = inputs;
                altered.window.sink = unsafe { Tensor::new(ptr, [1], [1], 4)? };
                assert_eq!(
                    IndexedAttentionPlan::new(&ops.indexed, altered, out, 0).is_err(),
                    overlapping
                );
                altered = inputs;
                altered.window.inv_rotary = unsafe { Tensor::new(ptr, [8], [1], 32)? };
                assert_eq!(
                    IndexedAttentionPlan::new(&ops.indexed, altered, out, 0).is_err(),
                    overlapping
                );
            }
            let storage = s.alloc_zeros::<u8>(528)?;
            for (offset, overlap) in [(496, true), (512, false)] {
                let mut codes = TensorMut(view(&storage, &s, 0, [1, 512], [512, 1])?);
                let mut scales = TensorMut(view(&storage, &s, offset, [1, 16], [16, 1])?);
                assert_eq!(
                    ops.act_quant(&s, inputs.window.q, &mut codes, &mut scales)
                        .is_err(),
                    overlap
                );
            }
            for row in [1usize, 0, 1] {
                let plan = IndexedAttentionPlan::new(
                    &ops.indexed,
                    inputs,
                    view(&output, &s, row * 512, [1, 512], [512, 1])?,
                    row as u32,
                )?;
                #[cfg(feature = "cuda")]
                assert_eq!(plan.kernel.cu_function(), ops.indexed.cu_function());
                plan.run(&s)?;
            }
            let result = s.clone_dtoh(&output)?;
            ensure!(result[..512].iter().all(|&v| v == bf16::from_f32(0.5)));
            ensure!(result[512..1024].iter().all(|&v| v == bf16::ONE));
            ensure!(result[1024] == bf16::NEG_ONE);
        }
        Ok(())
    }

    #[derive(serde::Deserialize)]
    struct Cell {
        layer: usize,
        position: usize,
        ratio: u32,
        capacity: u32,
        query: Vec<u16>,
        raw_codes: Vec<u8>,
        raw_scales: Vec<u8>,
        compressed_codes: Vec<u8>,
        compressed_scales: Vec<u8>,
        selected: Vec<i32>,
        sink: Vec<f32>,
        output: Vec<u16>,
        spread: f64,
        bound: f64,
        reference_stores: String,
    }
    #[derive(serde::Deserialize)]
    struct Fixture {
        reference_only: bool,
        candidate_seen: bool,
        cells: Vec<Cell>,
    }

    struct Outcome {
        raw: usize,
        exempt: usize,
        defects: usize,
        maximum: f64,
        score_control: bool,
    }

    fn cell(
        ctx: &Arc<CudaContext>,
        indexed: &CudaFunction,
        record: &Cell,
        graph: bool,
        control: bool,
        publisher: &[f32],
    ) -> Result<Outcome> {
        let s = ctx.new_stream()?;
        let q = s.clone_htod(
            &record
                .query
                .iter()
                .copied()
                .map(bf16::from_bits)
                .collect::<Vec<_>>(),
        )?;
        let raw = s.clone_htod(&record.raw_codes)?;
        let raw_scales = s.clone_htod(&record.raw_scales)?;
        let packed = s.clone_htod(&record.compressed_codes)?;
        let packed_scales = s.clone_htod(&record.compressed_scales)?;
        let mut ids = record.selected.clone();
        if control && !ids.is_empty() {
            ids.pop();
        }
        ids.resize(512, -1);
        let selected = s.clone_htod(&ids)?;
        let count = s.clone_htod(&[((record.position + 1) / record.ratio as usize) as u32])?;
        let sink = s.clone_htod(&record.sink)?;
        let inverse = s.clone_htod(&[1.0f32, 0.0].repeat(32))?;
        let slots = s.alloc_zeros::<i32>(128)?;
        let meta = s.clone_htod(&[
            record.position as i32,
            1,
            record.position as i32 + 1,
            (record.capacity as i32 * record.ratio as i32).max(record.position as i32 + 1),
            1,
            0,
            0,
            0,
        ])?;
        let out = s.clone_htod(&vec![bf16::from_f32(127.0); 64 * 512 + 16])?;
        let plan = IndexedAttentionPlan::new(
            indexed,
            IndexedInputs {
                window: LwaInputs {
                    q: view(&q, &s, 0, [64, 512], [512, 1])?,
                    k_codes: view(&raw, &s, 0, [128, 512], [512, 1])?,
                    k_scales: view(&raw_scales, &s, 0, [128, 16], [16, 1])?,
                    slot_ids: view(&slots, &s, 0, [128], [1])?,
                    sink: view(&sink, &s, 0, [64], [1])?,
                    inv_rotary: view(&inverse, &s, 0, [64], [1])?,
                },
                packed: view(&packed, &s, 0, [record.capacity, 256], [256, 1])?,
                scales: view(&packed_scales, &s, 0, [record.capacity, 32], [32, 1])?,
                selected: view(&selected, &s, 0, [1, 512], [512, 1])?,
                committed: view(&count, &s, 0, [1], [1])?,
                sequence: SeqRef {
                    ptr: meta.device_ptr(&s).0,
                },
                ratio: record.ratio,
            },
            view(&out, &s, 0, [64, 512], [512, 1])?,
            0,
        )?;
        if graph {
            let captured = crate::backend::cuda::moe::testing::capture(&s, || {
                plan.run(&s)?;
                Ok(())
            })?;
            captured.launch()?;
        } else {
            plan.run(&s)?;
        }
        let got = s.clone_dtoh(&out)?;
        ensure!(
            got[64 * 512..].iter().all(|v| *v == bf16::from_f32(127.0)),
            "indexed attention output guard overwritten"
        );
        ensure!(
            record.output.len() == 64 * 512 && record.bound == 3.0 * record.spread,
            "indexed reference extent/freeze formula"
        );
        let reference: Vec<bf16> = record.output.iter().copied().map(bf16::from_bits).collect();
        let (maximum, _) =
            crate::verify::max_abs_rmse("latent.indexed", &got[..reference.len()], &reference)?;
        let defects = got[..reference.len()]
            .iter()
            .zip(&reference)
            .filter(|(actual, reference)| {
                (f64::from(actual.to_f32()) - f64::from(reference.to_f32())).abs() > record.bound
            })
            .count();
        let trace = s.clone_htod(&vec![f32::NAN; certificate::TRACE_LEN])?;
        let kernel = cubin::module(ctx, "latent_window_attention")?
            .load_function("latent_indexed_attention_trace")?;
        let v = plan.inputs;
        unsafe {
            s.launch_builder(&kernel)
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
                .arg(&plan.output.ptr)
                .arg(&plan.shape[0])
                .arg(&plan.shape[1])
                .arg(&plan.shape[2])
                .arg(&plan.shape[3])
                .arg(&plan.shape[4])
                .arg(&plan.shape[5])
                .arg(&plan.shape[6])
                .arg(&plan.scale)
                .arg(&trace.device_ptr(&s).0)
                .launch(plan.grid)?;
        }
        let traced = s.clone_dtoh(&out)?;
        ensure!(
            got.iter()
                .zip(&traced)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "indexed instrumentation changed output bits"
        );
        let mut stores = s.clone_dtoh(&trace)?;
        let prove = |candidate: &[f32]| {
            certificate::prove(certificate::Inputs {
                layer: record.layer,
                position: record.position,
                query: [&record.query, &record.query],
                sink: &record.sink,
                candidate,
                publisher,
                output: &got[..64 * 512],
                expected: &record.output,
            })
        };
        let proof = prove(&stores)?;
        let chain_defects = proof.store_defects + proof.operand_defects;
        let exempt = if chain_defects == 0 { defects } else { 0 };
        let mut score_control = false;
        if record.layer == 2 && record.position == 1 && !graph && !control {
            stores[19 * 64] += 1.0;
            let mutant = prove(&stores)?;
            score_control = mutant.store_defects > 0;
            println!(
                "MIXED_ATTENTION_SCORE_CONTROL planted_qk_plus_one detected={score_control} store_defects={}",
                mutant.store_defects
            );
            ensure!(score_control, "indexed planted score control escaped");
        }
        ensure!(
            proof.output_differences >= defects,
            "indexed certificate output count mismatch"
        );
        Ok(Outcome {
            raw: defects,
            exempt,
            defects: if chain_defects == 0 {
                0
            } else {
                defects.max(chain_defects)
            },
            maximum,
            score_control,
        })
    }

    #[test]
    #[ignore]
    fn indexed_attention_publisher_gpu() -> Result<()> {
        ensure!(
            std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let path = std::env::var_os("D1_MIXED_REFERENCE").context("D1_MIXED_REFERENCE required")?;
        let path = std::path::PathBuf::from(path);
        let reference: Fixture = serde_json::from_slice(&std::fs::read(&path)?)?;
        ensure!(
            reference.reference_only && !reference.candidate_seen && !reference.cells.is_empty(),
            "mixed floor not reference-only"
        );
        let ctx = CudaContext::new(0)?;
        let ops = LatentWindowAttention::new(&ctx)?;
        let mut defects = 0;
        let mut controls = std::collections::BTreeSet::new();
        let mut cases = 0;
        let mut raw = 0;
        let mut exempt = 0;
        let mut score_controls = 0;
        // 2026-10-29: rule-B chain certificates use actual stores; the reference floor is unchanged.
        for record in &reference.cells {
            let bytes = std::fs::read(
                path.parent()
                    .context("mixed fixture parent")?
                    .join(&record.reference_stores),
            )?;
            ensure!(
                bytes.len() == certificate::TRACE_LEN * 4,
                "publisher store record extent"
            );
            let publisher: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            for graph in [false, true] {
                let result = cell(&ctx, &ops.indexed, record, graph, false, &publisher)?;
                println!(
                    "MIXED_ATTENTION layer={} position={} graph={graph} max={:e} limit={:e} raw={} exempt={} defects={}",
                    record.layer,
                    record.position,
                    result.maximum,
                    record.bound,
                    result.raw,
                    result.exempt,
                    result.defects
                );
                raw += result.raw;
                exempt += result.exempt;
                defects += result.defects;
                score_controls += usize::from(result.score_control);
                cases += 1;
            }
            if !record.selected.is_empty() && !controls.contains(&record.layer) {
                let result = cell(&ctx, &ops.indexed, record, false, true, &publisher)?;
                let bad = result.defects;
                let max = result.maximum;
                println!(
                    "MIXED_ATTENTION_CONTROL layer={} position={} dropped_selected_position max={max:e} detected={}",
                    record.layer,
                    record.position,
                    bad > 0
                );
                if bad > 0 {
                    controls.insert(record.layer);
                }
            }
        }
        let owners: std::collections::BTreeSet<_> =
            reference.cells.iter().map(|c| c.layer).collect();
        println!(
            "MIXED_ATTENTION_RESULT cases={cases} raw={raw} exempt={exempt} defects={defects} score_controls={score_controls} controls={} owners={}",
            controls.len(),
            owners.len()
        );
        ensure!(
            controls == owners && score_controls == 1,
            "mixed attention wrong-selection control escaped"
        );
        ensure!(defects == 0, "mixed attention candidate DEFECT");
        Ok(())
    }
}
