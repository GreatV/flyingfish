#[cfg(test)]
use super::placement::{PlacementFacts, choose_single_video_dit, trace_placement_pool};
use super::{
    budget_fill::{DenseTier, Element, H3Budget, upload_runtime_half},
    launch::{
        BlockContext, BlockKernels, BlockWork, Conditioning, GatedAddRms, HIDDEN_NORM_THREADS,
        HeadRows, Modulation, NormRows, Scale2Sources, bind_low_precision, block_forward,
        block_forward_tail, forward_block, fuse_cross_block, pointer, projection,
        projection_from_view, projection_product, rows_view, scale2_tail,
    },
    pipeline,
    placement::{
        ImagePlacementArgs, ImagePlacementChooser, Placement, StageLayers, VideoPlacementArgs,
        VideoPlacementChooser, bind_layers, choose_single_image_dit, dense_sizing, place_layers,
        place_projection, place_stored_layers, preload_resident_dense_storage,
        preload_stored_resident_linears, require_resident_norms, resident_block_names,
        stored_allocation_bytes, stored_allocation_costs, stored_layer_table,
    },
    platform::{self, Fp16StoreBatch, ImageWide, charge_low_precision_attention, open_blas},
    storage::{
        AdalnTable, BlockWeights, BoundFfn, FF_IN, FF_OUT, FFN_CHUNK_ROWS, FfnBlockProfile,
        FfnPlan, FfnStorage, GgufFp16Check, LINEAR_ROLES, MatrixLayout, OUT, Source, matrix,
        matrix_layout, vector,
    },
};
#[cfg(feature = "cuda")]
use super::{
    launch::{WideResidual, f32_matrix, projection_bias},
    storage::{BlockLinear, Q, QUALIFIED_ROLES, qualification_plan_family},
};
use crate::backend::gpu::CudaFunction;
use crate::backend::gpu::CudaModule;
use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::CudaStream;
use crate::backend::gpu::Device;
use crate::backend::gpu::PushKernelArg;
use crate::backend::gpu::calibrate::closure::Closure;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::cubin;
use crate::backend::gpu::ops::attention::flash::Flash;
use crate::backend::gpu::ops::attention::verification::Shape;
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::common as ops;
use crate::backend::gpu::ops::common::flat;
use crate::backend::gpu::ops::linear::LinearBiasMode;
use crate::backend::gpu::weights::disk_read::ReadKind;
use crate::format::checkpoint::MappedCheckpoint;
use crate::format::checkpoint::TensorManifest;
use crate::models::minimax_h3::AdalnPlan;
use crate::models::minimax_h3::H3Spec;
use crate::models::minimax_h3::ImageLayout;
use crate::models::minimax_h3::ImageSchedule;
use crate::models::minimax_h3::ImageSpec;
use crate::models::minimax_h3::image_row_plan;
use crate::models::minimax_h3::rotary_rows;
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use safetensors::Dtype;
use std::{collections::BTreeMap, path::Path, rc::Rc, sync::Arc};

/// `[text | conditioning video | audio | generated video]` row ranges of a packed layout.
#[derive(Clone, Copy)]
struct Ranges {
    text: usize,
    condition: usize,
    audio_start: usize,
    audio: usize,
    video_start: usize,
    rows: usize,
}

impl Ranges {
    fn of(layout: &crate::models::minimax_h3::PackedLayout) -> Result<Self> {
        let text = layout.text_indices.len();
        let condition = layout.condition_video_rows;
        let audio = layout.audio_indices.len();
        let audio_start = text + condition;
        let video_start = audio_start + audio;
        let rows = layout.rows();
        ensure!(
            layout
                .text_indices
                .iter()
                .enumerate()
                .all(|(i, &r)| r as usize == i)
                && layout
                    .audio_indices
                    .iter()
                    .enumerate()
                    .all(|(i, &r)| r as usize == audio_start + i)
                && layout.video_indices.iter().enumerate().all(|(i, &r)| {
                    r as usize
                        == if i < condition {
                            text + i
                        } else {
                            video_start + i - condition
                        }
                }),
            "packed layout is not [text | conditions | audio | video]"
        );
        Ok(Self {
            text,
            condition,
            audio_start,
            audio,
            video_start,
            rows,
        })
    }
}

/// Teacher-forced inputs of one evaluation: patchified video rows `[video rows, 96]` (conditioning first) and audio
/// rows `[audio rows, 32]` in F32, text states `[text rows, text_dim]` in BF16, and each sequence row's AdaLN pair and
/// timestep from `AdalnPlan`.
pub(crate) struct StepInputs<'a> {
    pub video: &'a CudaSlice<f32>,
    pub audio: &'a CudaSlice<f32>,
    pub text: &'a CudaSlice<bf16>,
    pub row_pairs: &'a CudaSlice<u32>,
    pub row_timesteps: &'a CudaSlice<u32>,
}

#[cfg(test)]
pub(super) struct SampleTrace {
    pub(super) video: Vec<f32>,
    pub(super) audio: Vec<f32>,
    pub(super) video_velocity: Vec<f32>,
    pub(super) audio_velocity: Vec<f32>,
}

/// The transformer over one request layout: F32 patch and output projections, BF16 text embedder, norms, refiner
/// blocks and LoRA factors resident; the 50 transformer blocks' matrices placed by `DensePlacement` from the sensed
/// VRAM and host budgets (resident, or device slots fed from pinned host memory or the disk tier).
struct DitUpdateKernels {
    bias: CudaFunction,
    input_placement: CudaFunction,
    vision_ops: Arc<CudaModule>,
    euler: CudaFunction,
}

impl DitUpdateKernels {
    fn load(s: &Arc<CudaStream>) -> Result<Self> {
        let vision_ops = cubin::module(s.context(), "vision_ops")?;
        Ok(Self {
            bias: vision_ops.load_function("vision_bias_f32")?,
            input_placement: vision_ops.load_function("bias_place_half")?,
            vision_ops,
            euler: cubin::module(s.context(), "flow")?.load_function("euler_blend_f32")?,
        })
    }
}

/// A HyperFlow kept block loads its stored int8, low-rank, or dense factor. A dropped block is identity.
pub(crate) struct Dit {
    context_check: Option<(Rc<GgufFp16Check>, u32)>,
    ranges: Ranges,
    proj_in: [CudaSlice<f32>; 2],
    audio_proj_in: [CudaSlice<f32>; 2],
    proj_out: [CudaSlice<f32>; 2],
    audio_proj_out: [CudaSlice<f32>; 2],
    context: [CudaSlice<bf16>; 2],
    final_norm: CudaSlice<bf16>,
    norm_out: CudaSlice<bf16>,
    refiners: Vec<BlockWeights>,
    blocks: Vec<BlockWeights>,
    pub(super) tier: Option<DenseTier>,
    pub(crate) ffn_plan: FfnPlan,
    rotary: CudaSlice<bf16>,
    x: CudaSlice<bf16>,
    pub(super) work: BlockWork,
    flash: Flash,
    pub(super) text: CudaSlice<bf16>,
    pub(super) text_work: BlockWork,
    text_flash: Flash,
    scratch: CudaSlice<f32>,
    update: DitUpdateKernels,
    /// Velocity of the generated video rows, `[generated rows, 96]`.
    pub video: CudaSlice<f32>,
    /// Velocity of the audio rows, `[audio rows, 32]`.
    pub audio: CudaSlice<f32>,
    #[cfg(test)]
    pub(super) trace: Option<Vec<SampleTrace>>,
    #[cfg(test)]
    pub(super) trace_gate: Option<(
        &'static str,
        Rc<std::cell::RefCell<pipeline::CompositionGate>>,
    )>,
    #[cfg(test)]
    pub(super) refiner_trace: Option<Vec<bf16>>,
}

fn bind_video_ffn(
    (d, blas, budget): (&Device, &mut Blas, &mut H3Budget),
    (spec, profile, r): (&H3Spec, &FfnBlockProfile, usize),
    (work, x): (&mut BlockWork, &CudaSlice<bf16>),
    pending: usize,
) -> Result<BoundFfn> {
    let s = &d.stream;
    let h = spec.hidden;
    let hyperflow = spec.is_hyperflow()?;
    if !hyperflow {
        for (output, input) in [(r, h), (r, spec.ffn)] {
            blas.bind_row_family(crate::backend::setup::LinearShape {
                rows: FFN_CHUNK_ROWS,
                output,
                input,
            })?;
        }
    }
    let ffn_budget = budget.device_available_after("video_ffn", pending)?;
    let mut choices = if hyperflow {
        work.ffn_choices::<false>(blas, spec, profile, ffn_budget)?
    } else {
        work.ffn_choices::<true>(blas, spec, profile, ffn_budget)?
    };
    let pad_reason = if !blas.pad_ffn_input(spec.hidden, spec.ffn)
        || (!hyperflow && !blas.pad_ffn_input(r, spec.ffn))
    {
        "ineligible"
    } else if let Some(p) = choices
        .iter_mut()
        .filter(|p| p.storage == FfnStorage::HalfAlias)
        .max_by_key(|p| p.chunk)
    {
        let alloc =
            FfnPlan::gated_allocation(p.chunk, FfnStorage::PaddedHalfAlias.gated_pitch(spec.ffn))?;
        if alloc <= ffn_budget {
            p.storage = FfnStorage::PaddedHalfAlias;
            p.allocation = alloc;
            "padded"
        } else {
            "budget_insufficient"
        }
    } else {
        "ineligible"
    };
    let chosen = FfnPlan::select(&choices, ffn_budget)?;
    let previous = *choices
        .iter()
        .find(|p| p.chunk == work.chunk)
        .context("main FFN baseline missing")?;
    if work.rows > FFN_CHUNK_ROWS && profile.has_dense_ffn() {
        if hyperflow {
            work.ffn_cost::<false>(
                blas,
                spec,
                profile,
                (work.chunk, previous.storage, previous.allocation),
                true,
            )?;
        } else {
            work.ffn_cost::<true>(
                blas,
                spec,
                profile,
                (work.chunk, previous.storage, previous.allocation),
                true,
            )?;
        }
    }
    let ws_before = blas.workspace_bytes();
    let ffn_before = work.ffn_device_bytes();
    blas.bind_workspace(chosen.workspace)?;
    let residual = (
        pointer(x, s),
        x.len().checked_mul(2).context("residual bytes")?,
    );
    if hyperflow {
        work.bind_ffn::<false>((s, blas), (spec, profile), chosen, residual)?;
        if spec.int8_convrot.is_some() {
            work.product[FF_IN] = crate::backend::gpu::ops::convrot::gate_up_product_order(
                d,
                [work.chunk, work.rows % work.chunk],
                (h, 2 * spec.ffn),
            )?;
            let width = spec.heads * spec.head_dim;
            work.plan_rotation(d, spec)?;
            work.qkv_product =
                crate::backend::gpu::ops::convrot::n_fast_product(d, work.rows, (h, width))?;
            work.product[OUT][0] =
                crate::backend::gpu::ops::convrot::n_fast_product(d, work.rows, (width, h))?;
            for (i, rows) in [work.chunk, work.rows % work.chunk].into_iter().enumerate() {
                work.product[FF_OUT][i] =
                    crate::backend::gpu::ops::convrot::n_fast_product(d, rows, (spec.ffn, h))?;
            }
            if crate::backend::diagnostics_enabled() {
                eprintln!(
                    "CONVROT_QKV_PRODUCT_SELECT rows={} k={h} n={width} l2_bytes={} kernel={}",
                    work.rows,
                    d.info.l2_bytes,
                    work.qkv_product.symbol_name_for(&d.info.arch)
                );
                eprintln!(
                    "CONVROT_N_FAST_PRODUCTS out={:?} down={:?}",
                    work.product[OUT][0], work.product[FF_OUT]
                );
            }
        }
    } else {
        work.bind_ffn::<true>((s, blas), (spec, profile), chosen, residual)?;
    }
    s.synchronize()?;
    let before_charged = if ffn_before == 0 {
        0
    } else {
        stored_allocation_bytes(ffn_before, budget.device_granularity)?
    };
    budget.release_device(before_charged)?;
    budget.charge_device("video_ffn", work.ffn_device_bytes())?;
    budget.charge_device(
        "video_ffn_workspace",
        blas.workspace_bytes().saturating_sub(ws_before),
    )?;
    if crate::backend::diagnostics_enabled() {
        let q_raw_ptr = work.attn_ptr(s, work.q_raw_offset());
        let k_raw_ptr = work.attn_ptr(s, work.k_raw_offset());
        eprintln!(
            "{}",
            serde_json::json!({"h3_ffn_storage":{
                "hidden_ptr":work.hidden.ptr,"hidden_shape":work.hidden.shape,"hidden_span_bytes":work.hidden.span_bytes,
                "gated_ptr":work.gated.ptr,"gated_shape":work.gated.shape,"gated_span_bytes":work.gated.span_bytes,
                "attention_kv_ptr":pointer(&work.attention_kv,s),"attention_kv_bytes":2*work.attention_kv.len(),
                "q_raw_ptr":q_raw_ptr,"q_raw_bytes":2*work.attn_stride,
                "k_raw_ptr":k_raw_ptr,"k_raw_bytes":2*work.attn_stride,
                "storage":chosen.storage.as_str(),
                "gated_stride": work.gated.stride[0],
                "pad_reason": pad_reason,
                "owned": work.ffn_hidden.is_some() || work.ffn_gated.is_some(),
                "device_remaining_bytes": budget.device_remaining}})
        );
    }
    Ok(BoundFfn {
        rows: work.rows,
        plan: chosen,
        workspace_budget: ffn_budget,
    })
}

/// Both comparison stripes are disjoint from the packed output prefix and the input.
#[cfg(feature = "cuda")]
fn packed_prefix_rows(tensor: Tensor<bf16, 2>, rows: usize) -> Result<Tensor<bf16, 2>> {
    let mut view = tensor.prefix_rows(u32::try_from(rows)?)?;
    ensure!(
        view.stride == [u64::from(view.shape[1]), 1],
        "dense Lt qualification requires packed matrices"
    );
    let span = u64::from(view.shape[0])
        .checked_mul(u64::from(view.shape[1]))
        .and_then(|n| n.checked_mul(std::mem::size_of::<bf16>() as u64))
        .context("dense setup matrix span overflow")?;
    ensure!(
        span <= view.span_bytes,
        "dense setup matrix span exceeds backing view"
    );
    view.span_bytes = span;
    view.validate()?;
    Ok(view)
}

#[cfg(feature = "cuda")]
pub(super) fn check_qualify_views(
    rows: usize,
    input: &Tensor<bf16, 2>,
    output: Tensor<bf16, 2>,
    copies: &[Tensor<bf16, 2>; 2],
) -> Result<Tensor<bf16, 2>> {
    let out_view = packed_prefix_rows(output, rows)?;
    crate::backend::gpu::contracts::no_overlap(
        &out_view,
        &copies[0],
        "dense_lt output",
        "reference",
    )?;
    crate::backend::gpu::contracts::no_overlap(&out_view, &copies[1], "dense_lt output", "v_raw")?;
    crate::backend::gpu::contracts::no_overlap(input, &copies[0], "dense_lt input", "reference")?;
    crate::backend::gpu::contracts::no_overlap(input, &copies[1], "dense_lt input", "v_raw")?;
    Ok(out_view)
}

#[cfg(feature = "cuda")]
fn qualify_projections(
    blocks: &[BlockWeights],
    refiners: &[BlockWeights],
    work: &BlockWork,
    blas: &Blas,
    source: &CudaSlice<bf16>,
    image: bool,
) -> Result<()> {
    let stream = blas.stream();
    let block = blocks
        .iter()
        .chain(refiners)
        .find(|b| b.storage.is_some())
        .context("MiniMax dense setup requires a resident published block")?;
    ensure!(
        work.rows > 0
            && work.rows <= work.capacity
            && work.normed.len().is_multiple_of(work.capacity),
        "attention-out rows"
    );
    let hidden = work.normed.len() / work.capacity;
    let width = work.v_raw.len() / work.capacity;
    let tail = work.rows % work.chunk;
    let qualify =
        |role: usize, rows: usize, input: Tensor<bf16, 2>, output: Tensor<bf16, 2>| -> Result<()> {
            let BlockLinear::Dense { weight, .. } = block.linears[role] else {
                bail!("MiniMax qualification expected a dense projection");
            };
            let out_width = weight.shape[0] as usize;
            let copies = work.dense_comparison_views(stream, role, rows, out_width)?;
            let out_view = check_qualify_views(rows, &input, output, &copies)?;
            let ffn = matches!(role, FF_IN | FF_OUT);
            blas.bind_dense_projection(
                [weight, input, out_view],
                copies,
                source,
                ffn.then_some(tail),
                qualification_plan_family(blas.bf16_row_family(), role),
                image && work.rows == work.chunk,
            )
        };
    for role in QUALIFIED_ROLES {
        match role {
            Q => {
                let input = rows_view(&work.normed, stream, 0, work.rows, hidden, hidden)?;
                let output = work.attn_rows_view(stream, work.q_raw_offset(), work.rows, width)?;
                qualify(Q, work.rows, input, output)?;
            }
            FF_IN => {
                for m in [work.chunk, tail].into_iter().filter(|&n| n > 0) {
                    let input = rows_view(&work.normed, stream, 0, m, hidden, hidden)?;
                    qualify(FF_IN, m, input, work.hidden)?;
                }
            }
            FF_OUT => {
                for m in [work.chunk, tail].into_iter().filter(|&n| n > 0) {
                    let input = packed_prefix_rows(work.gated, m)?;
                    let output = rows_view(&work.normed, stream, 0, m, hidden, hidden)?;
                    qualify(FF_OUT, m, input, output)?;
                }
            }
            OUT => {
                let input = rows_view(
                    &work.attention_kv,
                    stream,
                    work.q_raw_offset(),
                    work.rows,
                    width,
                    width,
                )?;
                let output = rows_view(&work.normed, stream, 0, work.rows, hidden, hidden)?;
                qualify(OUT, work.rows, input, output)?;
            }
            _ => bail!("unsupported MiniMax qualification role {role}"),
        }
    }
    Ok(())
}

fn load_dense_blocks<const LORA: bool>(
    (d, budget): (&Device, &H3Budget),
    spec: &H3Spec,
    layers: &[usize],
    tier: Option<&DenseTier>,
    base: &mut Source<'_>,
    (rank, mut lora): (usize, Option<&mut Source<'_>>),
) -> Result<Vec<BlockWeights>> {
    let s = &d.stream;
    let dense = tier.map(|tier| &tier.dense);
    let name = |layer| format!("transformer_blocks.{layer}");
    let resident = resident_block_names(layers.len(), dense.map(|d| &d.plan), name);
    let mut preloaded = preload_resident_dense_storage(
        (d, budget),
        base,
        &resident,
        &LINEAR_ROLES,
        "dit-resident",
    )?;
    #[cfg(test)]
    if !LORA {
        eprintln!(
            "H3_IMAGE_PRELOAD resident={} loaded={}",
            resident.len(),
            preloaded.len()
        );
    }
    let in_place = dense.map_or_else(Vec::new, |d| d.in_place_layers());
    let mut blocks = Vec::with_capacity(layers.len());
    for (layer, &bytes) in layers.iter().enumerate() {
        let block = name(layer);
        let lora = lora.as_deref_mut();
        blocks.push(if in_place.contains(&layer) {
            BlockWeights::in_place::<LORA>(s, spec, rank, &block, base, lora)?
        } else if let Some(streaming) = dense.filter(|d| d.plan.slots[layer].is_some()) {
            let at = streaming.pointer(layer, 0, bytes)?;
            BlockWeights::streamed::<LORA>(s, spec, rank, &block, at, base, lora)?
        } else if let Some((layout, storage)) = preloaded.remove(&layer) {
            let at = pointer(&storage, s);
            let mut weights = BlockWeights::with_linears::<LORA>(
                s,
                spec,
                rank,
                &block,
                (at, &layout),
                base,
                lora,
            )?;
            weights.storage = Some(storage);
            weights
        } else {
            BlockWeights::resident::<LORA>(s, spec, rank, &block, base, lora)?
        });
    }
    Ok(blocks)
}

impl Dit {
    pub(super) fn dense_blocks(&self) -> bool {
        self.blocks
            .iter()
            .flat_map(|b| &b.linears)
            .all(|l| matches!(l, super::storage::BlockLinear::Dense { .. }))
    }

    #[cfg(test)]
    pub(crate) fn new(
        d: &Device,
        blas: &mut Blas,
        spec: &H3Spec,
        layout: (usize, &crate::models::minimax_h3::PackedLayout, &AdalnTable),
        (base, lora): (Source<'_>, Option<Source<'_>>),
        (placement, visits): (Placement, usize),
        budget: &mut H3Budget,
    ) -> Result<Self> {
        let hyperflow = spec.is_hyperflow()?;
        Self::with_placement(
            (d, blas, budget),
            spec,
            layout,
            (base, lora),
            (visits, false),
            &mut |budget, args, bind_ffn| {
                choose_single_video_dit(
                    budget,
                    args,
                    bind_ffn,
                    (hyperflow, placement, visits, 0),
                    None,
                )
            },
        )
    }

    pub(super) fn with_placement(
        (d, blas, budget): (&Device, &mut Blas, &mut H3Budget),
        spec: &H3Spec,
        (rank, layout, table): (usize, &crate::models::minimax_h3::PackedLayout, &AdalnTable),
        (mut base, mut lora): (Source<'_>, Option<Source<'_>>),
        (visits, low_precision_attention): (usize, bool),
        choose: &mut VideoPlacementChooser<'_>,
    ) -> Result<Self> {
        let hyperflow = spec.is_hyperflow()?;
        ensure!(
            if hyperflow {
                rank == 0 && lora.is_none()
            } else {
                lora.is_some()
            },
            "HyperFlow requires no LoRA and rank0; MiniMax-H3 requires a LoRA source"
        );
        let s = &d.stream;
        let runtime = blas.runtime().map(Path::to_path_buf);
        base.gguf_check = GgufFp16Check::for_source(s, &base)?;
        let context_check = base
            .gguf_check
            .as_ref()
            .map(|check| -> Result<_> {
                Ok((
                    Rc::clone(check),
                    check.register(["context_embedder.weight".to_owned()])?,
                ))
            })
            .transpose()?;
        let ranges = Ranges::of(layout)?;
        let (h, r) = (spec.hidden, rank);
        let patch = spec.video_row_width();
        let mut pair = |name: &str, n: usize, k: usize| -> Result<[CudaSlice<f32>; 2]> {
            Ok([
                base.tensor(s, &format!("{name}.weight"), n * k)?,
                base.tensor(s, &format!("{name}.bias"), n)?,
            ])
        };
        let proj_in = pair("proj_in", h, patch)?;
        let audio_proj_in = pair("audio_proj_in", h, spec.audio_in_channels)?;
        let proj_out = pair("proj_out", patch, h)?;
        let audio_proj_out = pair("audio_proj_out", spec.audio_in_channels, h)?;
        let context = [
            base.tensor(s, "context_embedder.weight", h * spec.text_dim)?,
            base.tensor(s, "context_embedder.bias", h)?,
        ];
        let final_norm = base.tensor(s, "token_refiner.final_norm.weight", h)?;
        let norm_out = base.tensor(s, "norm_out.norm.weight", h)?;
        let refiner_names: Vec<(usize, String)> = (0..spec.refiner_layers)
            .map(|i| (i, format!("token_refiner.refiner_blocks.{i}")))
            .collect();
        let mut refiner_storage = preload_resident_dense_storage(
            (d, budget),
            &base,
            &refiner_names,
            &LINEAR_ROLES,
            "dit-refiners",
        )?;
        let refiners = if hyperflow {
            refiner_names
                .iter()
                .map(|(i, name)| match refiner_storage.remove(i) {
                    Some((layout, storage)) => {
                        let at = pointer(&storage, s);
                        let mut weights = BlockWeights::with_linears::<false>(
                            s,
                            spec,
                            r,
                            name,
                            (at, &layout),
                            &mut base,
                            None,
                        )?;
                        weights.storage = Some(storage);
                        Ok(weights)
                    }
                    None => BlockWeights::resident::<false>(s, spec, r, name, &mut base, None),
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            refiner_names
                .iter()
                .map(|(i, name)| match refiner_storage.remove(i) {
                    Some((layout, storage)) => {
                        let at = pointer(&storage, s);
                        let mut weights = BlockWeights::with_linears::<true>(
                            s,
                            spec,
                            r,
                            name,
                            (at, &layout),
                            &mut base,
                            lora.as_mut(),
                        )?;
                        weights.storage = Some(storage);
                        Ok(weights)
                    }
                    None => {
                        BlockWeights::resident::<true>(s, spec, r, name, &mut base, lora.as_mut())
                    }
                })
                .collect::<Result<Vec<_>>>()?
        };
        blas.prepare_biased(
            u32::try_from(ranges.text)?,
            u32::try_from(h)?,
            u32::try_from(spec.text_dim)?,
            vector(&context[1], s)?,
            LinearBiasMode::BeforeOutputRound,
        )?;
        let ws_before = blas.workspace_bytes();
        let mut work = BlockWork::new(s, spec, r, ranges.rows)?;
        let text_work = BlockWork::new(s, spec, r, ranges.text)?;
        if hyperflow {
            work.prepare::<false>(blas, spec)?;
            text_work.prepare::<false>(blas, spec)?;
        } else {
            work.prepare::<true>(blas, spec)?;
            text_work.prepare::<true>(blas, spec)?;
        }
        let ws_growth = blas.workspace_bytes().saturating_sub(ws_before);
        let flash = Flash::new(
            s.clone(),
            ranges.rows,
            spec.heads,
            spec.heads,
            spec.head_dim,
        )?
        .with_full_single_probability()?;
        let text_flash = Flash::new(
            s.clone(),
            ranges.text,
            spec.heads,
            spec.heads,
            spec.head_dim,
        )?
        .with_full_single_probability()?;
        let generated = ranges.rows - ranges.video_start;
        let scratch_rows = (ranges.condition + generated).max(ranges.audio);
        let x = s.alloc_zeros::<bf16>(ranges.rows * h)?;
        let text = s.alloc_zeros::<bf16>(ranges.text * h)?;
        let scratch = s.alloc_zeros::<f32>(scratch_rows * h)?;
        let video = s.alloc_zeros::<f32>(generated * patch)?;
        let audio = s.alloc_zeros::<f32>(ranges.audio * spec.audio_in_channels)?;
        let rotary = upload_runtime_half(
            s,
            d.info.arch.fp16_stored_half(),
            "rotary",
            &crate::models::minimax_h3::rotary_table(spec, layout),
        )?;
        let fixed_non_ffn = (proj_in[0].len()
            + proj_in[1].len()
            + audio_proj_in[0].len()
            + audio_proj_in[1].len()
            + proj_out[0].len()
            + proj_out[1].len()
            + audio_proj_out[0].len()
            + audio_proj_out[1].len()
            + scratch.len()
            + video.len()
            + audio.len())
            * 4
            + (context[0].len()
                + context[1].len()
                + final_norm.len()
                + norm_out.len()
                + x.len()
                + text.len()
                + rotary.len())
                * 2
            + refiners
                .iter()
                .map(BlockWeights::device_bytes)
                .sum::<usize>()
            + work.non_ffn_device_bytes()
            + text_work.device_bytes()
            + flash.allocated_bytes()
            + text_flash.allocated_bytes()
            + ws_growth
            + usize::from(context_check.is_some()) * size_of::<u32>();
        budget.charge_device("dit_fixed", fixed_non_ffn)?;
        budget.charge_device("dit_initial_ffn", work.ffn_device_bytes())?;
        charge_low_precision_attention(
            budget,
            &d.info.arch,
            work.rows,
            spec.heads,
            low_precision_attention,
        )?;

        let sizing = dense_sizing(
            &base.reader.dir,
            base.manifest,
            spec.layers,
            base.fp16_weights,
        )?;
        let lora_bytes = if hyperflow {
            0
        } else {
            lora.as_ref()
                .context("MiniMax-H3 LoRA source")?
                .manifest
                .entries
                .iter()
                .filter(|(name, _)| name.starts_with("transformer_blocks."))
                .map(|(_, entry)| entry.bytes)
                .sum::<usize>()
        };
        let mut owned = lora_bytes
            + spec.layers * 2 * (2 * h + 2 * spec.head_dim)
            + sizing.staging
            + sizing.transient;
        if hyperflow {
            let wscale = base
                .manifest
                .entries
                .iter()
                .filter(|(name, entry)| {
                    name.starts_with("transformer_blocks.")
                        && name.ends_with(".wscale")
                        && entry.load
                })
                .try_fold(0usize, |sum, (_, entry)| {
                    sum.checked_add(entry.bytes)
                        .context("HyperFlow wscale bytes")
                })?;
            owned = owned
                .checked_add(wscale)
                .context("HyperFlow wscale bytes")?;
        }
        let ffn_profile =
            FfnBlockProfile::from_manifest(spec, base.manifest, r, &d.info)?.with_visits(visits);
        let disk =
            ReadKind::Bounce.calibrate(&base.reader.dir, base.manifest, runtime.as_deref())?;
        let workers = disk.workers;
        let stored_table = if hyperflow {
            let (_, charged_owned) =
                stored_allocation_costs(base.manifest, spec, budget.device_granularity, owned)?;
            owned = charged_owned;
            Some(stored_layer_table(
                base.manifest,
                spec,
                &sizing,
                budget.device_granularity,
            )?)
        } else {
            None
        };
        let work_rows = work.rows;
        let (selected, dit_workers, bound_ffn) = {
            let mut bind_work = |budget: &mut H3Budget, pending: usize| {
                bind_video_ffn(
                    (d, blas, budget),
                    (spec, &ffn_profile, r),
                    (&mut work, &x),
                    pending,
                )
            };
            let args = match &stored_table {
                Some(table) => VideoPlacementArgs {
                    disk: disk.rate,
                    sizing: &sizing,
                    charged_device: &table.full_charged_device,
                    charged_slots: &table.full_charged_slots,
                    owned,
                    workers,
                    rows: work_rows,
                },
                None => VideoPlacementArgs {
                    disk: disk.rate,
                    sizing: &sizing,
                    charged_device: &sizing.layers,
                    charged_slots: &sizing.layers,
                    owned,
                    workers,
                    rows: work_rows,
                },
            };
            choose(budget, &args, &mut bind_work)?
        };
        let (tier, blocks) = if let Some(stored_table) = stored_table {
            let (tier, packed) = place_stored_layers(
                (d, budget),
                &mut base,
                spec,
                &sizing,
                stored_table,
                (visits, dit_workers, selected),
            )?;
            #[cfg(test)]
            trace_placement_pool(d, "after_streaming_slots")?;
            base.pack_vectors(s, spec)?;
            let dropped = spec
                .dropped_blocks
                .as_deref()
                .context("HyperFlow dropped blocks")?;
            let resident_layers: Vec<usize> = (0..packed.len())
                .filter(|layer| {
                    !dropped.contains(layer)
                        && !tier
                            .as_ref()
                            .is_some_and(|tier| tier.dense.plan.slots[*layer].is_some())
                })
                .collect();
            let mut preloaded =
                preload_stored_resident_linears((d, budget), spec, &mut base, &resident_layers)?;
            let in_place_layers: Vec<usize> = tier
                .as_ref()
                .map_or_else(Vec::new, |tier| tier.dense.in_place_layers());
            let mut blocks = Vec::with_capacity(spec.layers);
            for (layer, factors) in packed.iter().enumerate() {
                #[cfg(test)]
                let allocation_before = d.ctx.mem_get_info()?.0;
                if dropped.contains(&layer) {
                    blocks.push(BlockWeights::identity(s, spec, &mut base, layer)?);
                    #[cfg(test)]
                    eprintln!(
                        "{}",
                        serde_json::json!({"h3_allocation_block": {
                            "layer": layer, "dropped": true,
                            "free_before": allocation_before,
                            "free_after": d.ctx.mem_get_info()?.0,
                            "synchronized": false
                        }})
                    );
                    continue;
                }
                let name = format!("transformer_blocks.{layer}");
                let bytes = sizing.layers[layer];
                let in_place_layer = in_place_layers.contains(&layer);
                let slot = if in_place_layer {
                    None
                } else {
                    match tier.as_ref().map(|tier| &tier.dense) {
                        Some(streaming) if streaming.plan.slots[layer].is_some() => Some((
                            streaming.pointer(layer, 0, bytes)?,
                            factors.as_slice(),
                            streaming.plan.slot_bytes,
                        )),
                        _ => None,
                    }
                };
                let block = if in_place_layer {
                    BlockWeights::in_place_stored(s, spec, &name, &mut base, factors.as_slice())?
                } else {
                    match preloaded.remove(&layer) {
                        Some(linears) => BlockWeights::with_linears_ready::<false>(
                            s, spec, 0, &name, linears, &mut base, None,
                        )?,
                        None => BlockWeights::stored(s, spec, &name, &mut base, slot)?,
                    }
                };
                blocks.push(block);
                #[cfg(test)]
                eprintln!(
                    "{}",
                    serde_json::json!({"h3_allocation_block": {
                        "layer": layer, "dropped": false,
                        "resident": slot.is_none(), "logical_matrix_bytes": bytes,
                        "free_before": allocation_before,
                        "free_after": d.ctx.mem_get_info()?.0,
                        "synchronized": false
                    }})
                );
            }
            #[cfg(test)]
            trace_placement_pool(d, "after_stored_blocks")?;
            (tier, blocks)
        } else {
            let tier = bind_layers(
                StageLayers {
                    component: "dit",
                    source_layers: &sizing.source_layers,
                    roles: &LINEAR_ROLES,
                    visits: Some(visits),
                    workers: dit_workers,
                    upload_slot: false,
                    in_place: true,
                    deferred_host: true,
                },
                (d, budget),
                &mut base,
                selected,
                None,
                |layer| format!("transformer_blocks.{layer}"),
            )?;
            let blocks = load_dense_blocks::<true>(
                (d, budget),
                spec,
                &sizing.layers,
                tier.as_ref(),
                &mut base,
                (r, lora.as_mut()),
            )?;
            (tier, blocks)
        };
        #[cfg(test)]
        if let Some((layout, buffer)) = &base.vectors {
            let expected = base
                .vector_bytes
                .as_ref()
                .context("vector arena upload bytes missing")?;
            ensure!(
                s.clone_dtoh(buffer.as_ref())?.as_slice() == expected.as_slice(),
                "RUNNER_FAIL vector arena upload changed a byte"
            );
            eprintln!(
                "{}",
                serde_json::json!({"h3_vector_arena": {
                    "tensors": layout.offsets.len(), "storage_bytes": layout.bytes,
                    "logical_bytes": layout.offsets.values().map(|(_, bytes, _)| bytes).sum::<usize>(),
                    "alignment": 256, "device_allocations": 1, "upload_byte_differences": 0
                }})
            );
        }
        require_resident_norms(s, &blocks, &norm_out, h)?;
        let dit = Self {
            ranges,
            context_check,
            proj_in,
            audio_proj_in,
            proj_out,
            audio_proj_out,
            context,
            final_norm,
            norm_out,
            refiners,
            blocks,
            tier,
            ffn_plan: bound_ffn.plan,
            rotary,
            x,
            work,
            flash,
            text,
            text_work,
            text_flash,
            scratch,
            update: DitUpdateKernels::load(s)?,
            video,
            audio,
            #[cfg(test)]
            trace: None,
            #[cfg(test)]
            trace_gate: None,
            #[cfg(test)]
            refiner_trace: None,
        };
        #[cfg(not(feature = "cuda"))]
        let _ = table;
        #[cfg(feature = "cuda")]
        if !hyperflow && !d.info.arch.fp16_stored_half() {
            let source = &table.blocks;
            qualify_projections(&dit.blocks, &dit.refiners, &dit.work, blas, source, false)?;
        }
        Ok(dit)
    }

    /// `x = r * x + (1 - r) * (x + (1 - t) * v)` over `count` F32 latents at element `offset` of `x`, from grid
    /// points `k` and `k + 1`.
    pub(super) fn euler(
        &self,
        s: &Arc<CudaStream>,
        (x, offset, count): (&CudaSlice<f32>, usize, usize),
        v: &CudaSlice<f32>,
        grid: &crate::models::minimax_h3::Schedule,
        k: usize,
    ) -> Result<()> {
        ensure!(
            v.len() == count && offset + count <= x.len(),
            "Euler extent"
        );
        let step = 1.0f32 - grid.timesteps[k];
        let ratio = grid.sigmas[k + 1] / grid.sigmas[k];
        unsafe {
            s.launch_builder(&self.update.euler)
                .arg(&(pointer(x, s) + 4 * offset as u64))
                .arg(&pointer(v, s))
                .arg(&(count as u64))
                .arg(&step)
                .arg(&ratio)
                .arg(&(1.0f32 - ratio))
                .launch(flat(count))?;
        }
        Ok(())
    }

    /// The sampling chain in place on `[video rows, 96]` and `[audio rows, 32]` F32 latents: per evaluation of
    /// `plan`, the forward, then the Euler step of the generated video rows on the video grid and of every audio row
    /// on the audio grid; conditioning video rows stay fixed.
    pub(crate) fn sample(
        &mut self,
        c: &BlockContext<'_>,
        adaln: (&AdalnTable, &AdalnPlan),
        (video_grid, audio_grid): (
            &crate::models::minimax_h3::Schedule,
            &crate::models::minimax_h3::Schedule,
        ),
        (video, audio): (&CudaSlice<f32>, &CudaSlice<f32>),
        text: &CudaSlice<bf16>,
    ) -> Result<()> {
        let (table, plan) = adaln;
        ensure!(
            self.work.chunk == self.ffn_plan.chunk,
            "bound video FFN plan chunk {} differs from work chunk {}",
            self.ffn_plan.chunk,
            self.work.chunk
        );
        let s = c.s;
        let patch = c.spec.video_row_width();
        let counts = (
            u32::try_from(plan.pairs.len())?,
            u32::try_from(plan.timesteps.len())?,
        );
        ensure!(
            plan.row_pairs.len() == video_grid.timesteps.len()
                && plan.row_pairs.len() == audio_grid.timesteps.len(),
            "plan and grids differ in evaluations"
        );
        let condition = self.ranges.condition;
        let generated = self.ranges.rows - self.ranges.video_start;
        validate_step_indices(&plan.row_pairs, &plan.row_timesteps, self.ranges.rows)?;
        let mut row_pairs = s.alloc_zeros::<u32>(self.ranges.rows)?;
        let mut row_timesteps = s.alloc_zeros::<u32>(self.ranges.rows)?;
        for k in 0..plan.row_pairs.len() {
            #[cfg(test)]
            if let Some((case, _)) = &self.trace_gate {
                println!(
                    "HYPERFLOW_FORWARD case={case} phase=free step={k} state=START utc={}",
                    pipeline::composition_stamp()?
                );
            }
            s.memcpy_htod(&plan.row_pairs[k], &mut row_pairs)?;
            s.memcpy_htod(&plan.row_timesteps[k], &mut row_timesteps)?;
            self.evaluate(
                c,
                table,
                counts,
                &StepInputs {
                    video,
                    audio,
                    text,
                    row_pairs: &row_pairs,
                    row_timesteps: &row_timesteps,
                },
                k == 0,
            )?;
            self.euler(
                s,
                (video, condition * patch, generated * patch),
                &self.video,
                video_grid,
                k,
            )?;
            self.euler(s, (audio, 0, audio.len()), &self.audio, audio_grid, k)?;
            #[cfg(test)]
            if let Some(trace) = &mut self.trace {
                trace.push(SampleTrace {
                    video: s.clone_dtoh(video)?,
                    audio: s.clone_dtoh(audio)?,
                    video_velocity: s.clone_dtoh(&self.video)?,
                    audio_velocity: s.clone_dtoh(&self.audio)?,
                });
                if let Some((case, gate)) = &self.trace_gate {
                    gate.borrow_mut().sample_step(
                        case,
                        k,
                        trace.last().context("Runner FAIL free trace missing")?,
                    )?;
                }
            }
        }
        s.synchronize()?;
        Ok(())
    }
    /// Joins the streaming fills and reports whether the placement keeps every layer off the
    /// disk tier (the hoist guard).
    pub(crate) fn hoist_ready(&mut self) -> Result<bool> {
        match self.tier.as_mut() {
            Some(tier) => {
                tier.ready()?;
                Ok(tier.dense.plan.disk_bytes == 0)
            }
            None => Ok(true),
        }
    }

    fn refine_text(&mut self, c: &BlockContext<'_>, text: &CudaSlice<bf16>) -> Result<()> {
        let (s, spec, r) = (c.s, c.spec, self.ranges);
        let h = spec.hidden;
        let x = matrix(text, s, r.text, spec.text_dim)?;
        let y = matrix(&self.text, s, r.text, h)?;
        c.blas.linear_biased(
            matrix(&self.context[0], s, h, spec.text_dim)?,
            vector(&self.context[1], s)?,
            x,
            &mut TensorMut(y),
            LinearBiasMode::BeforeOutputRound,
        )?;
        if let Some((check, tag)) = &self.context_check {
            check.scan(s, *tag, x, y)?;
        }
        for refiner in &self.refiners {
            if spec.is_hyperflow()? {
                forward_block::<false>(
                    c,
                    &mut self.text_flash,
                    refiner,
                    &Conditioning::Plain,
                    &mut self.text,
                    &mut self.text_work,
                )?;
            } else {
                forward_block::<true>(
                    c,
                    &mut self.text_flash,
                    refiner,
                    &Conditioning::Plain,
                    &mut self.text,
                    &mut self.text_work,
                )?;
            }
        }
        c.kernels.rms_norm_f32(
            s,
            NormRows {
                input: pointer(&self.text, s),
                weight: pointer(&self.final_norm, s),
                output: pointer(&self.x, s),
                rows: r.text,
                dim: h,
                threads: HIDDEN_NORM_THREADS,
                eps: spec.final_norm_eps,
            },
        )
    }

    /// One teacher-forced evaluation; the velocities land in `self.video` and `self.audio`.
    #[cfg(test)]
    pub(crate) fn step(
        &mut self,
        c: &BlockContext<'_>,
        adaln: &AdalnTable,
        (pairs, timesteps): (u32, u32),
        inputs: &StepInputs<'_>,
    ) -> Result<()> {
        self.evaluate(c, adaln, (pairs, timesteps), inputs, true)
    }

    fn evaluate(
        &mut self,
        c: &BlockContext<'_>,
        adaln: &AdalnTable,
        (pairs, timesteps): (u32, u32),
        inputs: &StepInputs<'_>,
        refine_text: bool,
    ) -> Result<()> {
        if let Some((check, _)) = &self.context_check {
            c.s.memset_zeros(&mut *check.fault.borrow_mut())?;
        }
        let result = self.evaluate_layers(c, adaln, (pairs, timesteps), inputs, refine_text);
        if let Some((check, _)) = &self.context_check {
            check.finish(c.s)?;
        }
        result
    }

    fn evaluate_layers(
        &mut self,
        c: &BlockContext<'_>,
        adaln: &AdalnTable,
        (pairs, timesteps): (u32, u32),
        inputs: &StepInputs<'_>,
        refine_text: bool,
    ) -> Result<()> {
        if let Some(tier) = self.tier.as_mut() {
            tier.ready()?;
        }
        let (s, spec, r) = (c.s, c.spec, self.ranges);
        let h = spec.hidden;
        let video_rows = r.condition + (r.rows - r.video_start);
        let patch = spec.video_row_width();
        ensure!(
            inputs.video.len() == video_rows * patch
                && inputs.audio.len() == r.audio * spec.audio_in_channels
                && inputs.text.len() == r.text * spec.text_dim
                && inputs.row_pairs.len() == r.rows
                && inputs.row_timesteps.len() == r.rows,
            "evaluation inputs differ from the layout"
        );
        let fp16_batch = Fp16StoreBatch::begin(c.kernels.fp16_store, s, "video_step")?;
        fp16_batch.arm(
            s,
            &[
                (&c.kernels.norm_module, "norm"),
                (&c.kernels.act_module, "act"),
                (&c.kernels.modulate_module, "modulate"),
                (&self.update.vision_ops, "vision_ops"),
            ],
        )?;
        let count = r.text * h;
        if refine_text {
            self.refine_text(c, inputs.text)?;
            s.memcpy_dtod(&self.x.slice(..count), &mut self.text.slice_mut(..count))?;
        } else {
            s.memcpy_dtod(&self.text.slice(..count), &mut self.x.slice_mut(..count))?;
        }
        #[cfg(test)]
        if self.trace.is_some() {
            let prefix = s.clone_dtoh(&self.x.slice(..count))?;
            if refine_text {
                self.refiner_trace = Some(prefix);
            } else {
                let reference = self
                    .refiner_trace
                    .as_ref()
                    .context("missing refined text prefix")?;
                ensure!(
                    prefix
                        .iter()
                        .map(|w| w.to_bits())
                        .eq(reference.iter().map(|w| w.to_bits())),
                    "restored text prefix differs from the first evaluation"
                );
            }
        }
        projection_product(
            s,
            c.blas,
            &self.proj_in,
            (inputs.video, 0),
            (&self.scratch, video_rows),
        )?;
        place_projection(
            s,
            &self.update.input_placement,
            &self.scratch,
            &self.proj_in[1],
            &self.x,
            [video_rows, r.condition, r.text, r.video_start],
            (c.kernels.fp16_store, &self.update.vision_ops),
        )?;
        projection_product(
            s,
            c.blas,
            &self.audio_proj_in,
            (inputs.audio, 0),
            (&self.scratch, r.audio),
        )?;
        place_projection(
            s,
            &self.update.input_placement,
            &self.scratch,
            &self.audio_proj_in[1],
            &self.x,
            [r.audio, 0, 0, r.audio_start],
            (c.kernels.fp16_store, &self.update.vision_ops),
        )?;
        let block_rows = 6 * h * pairs as usize;
        let head_rows = HeadRows::new(
            pointer(&self.work.attention_kv, s),
            self.work.attention_kv.len() / 2,
            r.rows,
            r.audio_start,
            h,
        )?;
        let sources = Scale2Sources {
            head_rows,
            hidden: h,
            block_rows,
            pairs,
            timesteps,
            norm_eps: spec.norm_eps,
            final_eps: spec.final_norm_eps,
            table: pointer(&adaln.blocks, s),
            block_table_len: adaln.blocks.len(),
            norm_out_weight: pointer(&self.norm_out, s),
            norm_out_table: pointer(&adaln.norm_out, s),
            norm_table_len: adaln.norm_out.len(),
            row_pairs: pointer(inputs.row_pairs, s),
            row_timesteps: pointer(inputs.row_timesteps, s),
        };
        let fuse = fuse_cross_block(c.kernels);
        let mut fused_norm_out = false;
        self.work.skip_norm1 = false;
        for layer in 0..self.blocks.len() {
            let in_place = self.blocks[layer].is_in_place();
            if let Some(tier) = self.tier.as_mut() {
                if in_place {
                    let at = tier.ready()?.begin_in_place(layer)?;
                    self.blocks[layer].bind_in_place(at)?;
                } else {
                    tier.ready()?.begin(layer, s)?;
                }
            }
            let modulation = Modulation {
                table: &adaln.blocks,
                offset: layer * block_rows,
                entries: pairs,
                index: inputs.row_pairs,
            };
            let tail = if fuse {
                scale2_tail(&self.blocks, layer, &sources)?
            } else {
                None
            };
            fused_norm_out |= tail.as_ref().is_some_and(|tail| !tail.arms_norm1);
            let conditioning = Conditioning::Modulated {
                rotary: &self.rotary,
                modulation: &modulation,
            };
            let result = if spec.is_hyperflow()? {
                block_forward_tail::<false>(
                    c,
                    &mut self.flash,
                    &self.blocks[layer],
                    &conditioning,
                    &mut self.x,
                    &mut self.work,
                    tail,
                )
            } else {
                block_forward_tail::<true>(
                    c,
                    &mut self.flash,
                    &self.blocks[layer],
                    &conditioning,
                    &mut self.x,
                    &mut self.work,
                    tail,
                )
            };
            if let Some(tier) = self.tier.as_mut() {
                if in_place {
                    self.blocks[layer].unbind_in_place()?;
                    tier.ready()?.end_in_place(layer, s)?;
                } else {
                    tier.ready()?.end(layer, s)?;
                }
            }
            result?;
        }
        if !fused_norm_out {
            ensure!(
                adaln.norm_out.len() == timesteps as usize * 2 * h,
                "output-norm table extent"
            );
            let table = pointer(&adaln.norm_out, s);
            let norm = GatedAddRms {
                x: pointer(&self.x, s),
                y: 0,
                gate: 0,
                gate_index: 0,
                gate_stride: 0,
                gate_entries: 0,
                weight: pointer(&self.norm_out, s),
                output: head_rows.ptr,
                shift: table,
                scale: table + 2 * h as u64,
                norm_index: pointer(inputs.row_timesteps, s),
                norm_stride: 2 * h,
                norm_entries: timesteps,
                rows: r.rows,
                dim: h,
                eps: spec.final_norm_eps,
            };
            c.kernels.terminal_norm(s, &norm, head_rows, false)?;
        }
        let generated = r.rows - r.video_start;
        projection_from_view(
            c.s,
            c.blas,
            &self.update.bias,
            [&self.proj_out[0], &self.proj_out[1]],
            head_rows.view(r.video_start, generated)?,
            (&self.video, generated),
        )?;
        projection_from_view(
            c.s,
            c.blas,
            &self.update.bias,
            [&self.audio_proj_out[0], &self.audio_proj_out[1]],
            head_rows.view(r.audio_start, r.audio)?,
            (&self.audio, r.audio),
        )?;
        fp16_batch.finish(s)?;
        Ok(())
    }
}

mod conditioner;

mod image;

pub(in crate::backend::gpu::models) use conditioner::image_sample_with_device;
pub(crate) use conditioner::{
    Conditioner, ConditionerInput, ConditionerPrompt, conditioner_embeds, conditioner_rope,
    draw_normals, embedding_rows, generate_hyperflow, image_runs,
};
#[cfg(test)]
pub(crate) use conditioner::{ImageSampleTrace, image_sample_trace};
#[cfg(test)]
pub(super) use conditioner::{Matrix, MatrixViews, TEXT_ROLES, matrix_shapes};
pub use conditioner::{generate, image_sample};
use image::ImageCaptured;
pub(crate) use image::ImageDit;
#[cfg(any(test, feature = "rocm"))]
pub(crate) use image::ImageStepInputs;
pub(super) use image::validate_step_indices;
