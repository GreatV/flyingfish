#[cfg(test)]
use super::placement::{PlacementFacts, choose_single_video_dit, trace_placement_pool};
use super::{
    budget_fill::{DenseTier, Element, H3Budget, open_blas, upload_runtime_half},
    launch::{
        BlockContext, BlockKernels, BlockWork, Conditioning, Fp16StoreBatch, GatedAddRms,
        HIDDEN_NORM_THREADS, HeadRows, Modulation, NormRows, Scale2Sources, bind_low_precision,
        block_forward, block_forward_tail, forward_block, fuse_cross_block, pointer, projection,
        projection_from_view, projection_product, rows_view, scale2_tail,
    },
    pipeline,
    placement::{
        ImagePlacementArgs, ImagePlacementChooser, Placement, StageLayers, VideoPlacementArgs,
        VideoPlacementChooser, bind_layers, charge_low_precision_attention,
        choose_single_image_dit, dense_sizing, place_layers, place_projection, place_stored_layers,
        preload_resident_dense_storage, preload_stored_resident_linears, require_resident_norms,
        resident_block_names, stored_allocation_bytes, stored_allocation_costs, stored_layer_table,
    },
    storage::{
        AdalnTable, BlockWeights, BoundFfn, FF_IN, FF_OUT, FFN_CHUNK_ROWS, FfnBlockProfile,
        FfnPlan, GgufFp16Check, LINEAR_ROLES, MatrixLayout, OUT, Source, matrix, matrix_layout,
        vector,
    },
};
#[cfg(feature = "cuda")]
use super::{
    launch::{WideResidual, f32_matrix, projection_bias},
    storage::{BlockLinear, Q, qualification_plan_family},
};
use crate::{
    backend::{
        cuda::{
            Device,
            blas::Blas,
            closure::Closure,
            contracts::{Tensor, TensorMut},
            cubin,
            disk_read::dense_supply_workers,
            flash::Flash,
            linear::LinearBiasMode,
            ops,
            ops::flat,
            verification::Shape,
        },
        gpu::{CudaFunction, CudaModule, CudaSlice, CudaStream, PushKernelArg},
    },
    checkpoint::{MappedCheckpoint, TensorManifest},
    minimax_h3::{
        AdalnPlan, H3Spec, ImageLayout, ImageSchedule, ImageSpec, image_row_plan, rotary_rows,
    },
};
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
    fn of(layout: &crate::minimax_h3::PackedLayout) -> Result<Self> {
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
    bias: crate::backend::gpu::CudaFunction,
    input_placement: crate::backend::gpu::CudaFunction,
    vision_ops: Arc<CudaModule>,
    euler: crate::backend::gpu::CudaFunction,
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
        for (output, input) in [(r, h), (r, spec.ffn), (2 * spec.ffn, r), (h, r)] {
            blas.bind_row_family(crate::backend::setup::LinearShape {
                rows: FFN_CHUNK_ROWS,
                output,
                input,
            })?;
        }
    }
    let ffn_budget = budget.device_available_after("video_ffn", pending)?;
    let (choices, chosen) = if hyperflow {
        let choices = work.ffn_choices::<false>(blas, spec, profile, ffn_budget)?;
        let chosen = FfnPlan::select(&choices, ffn_budget)?;
        (choices, chosen)
    } else {
        let choices = work.ffn_choices::<true>(blas, spec, profile, ffn_budget)?;
        let chosen = FfnPlan::select(&choices, ffn_budget)?;
        (choices, chosen)
    };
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
            work.product[FF_IN] = crate::convrot::gate_up_product_order(
                d,
                [work.chunk, work.rows % work.chunk],
                (h, 2 * spec.ffn),
            )?;
            let width = spec.heads * spec.head_dim;
            work.plan_rotation(d, spec)?;
            work.qkv_product = crate::convrot::n_fast_product(d, work.rows, (h, width))?;
            work.product[OUT][0] = crate::convrot::n_fast_product(d, work.rows, (width, h))?;
            for (i, rows) in [work.chunk, work.rows % work.chunk].into_iter().enumerate() {
                work.product[FF_OUT][i] = crate::convrot::n_fast_product(d, rows, (spec.ffn, h))?;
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
pub(super) fn check_qualify_views(
    rows: usize,
    input: &Tensor<bf16, 2>,
    output: Tensor<bf16, 2>,
    copies: &[Tensor<bf16, 2>; 2],
) -> Result<Tensor<bf16, 2>> {
    let mut out_view = output.prefix_rows(u32::try_from(rows)?)?;
    ensure!(
        out_view.stride == [u64::from(out_view.shape[1]), 1],
        "dense Lt qualification requires packed output"
    );
    let span = u64::from(out_view.shape[0])
        .checked_mul(u64::from(out_view.shape[1]))
        .and_then(|n| n.checked_mul(std::mem::size_of::<bf16>() as u64))
        .context("dense setup output span overflow")?;
    ensure!(
        span <= out_view.span_bytes,
        "dense setup output span exceeds backing view"
    );
    out_view.span_bytes = span;
    out_view.validate()?;
    crate::backend::cuda::contracts::no_overlap(
        &out_view,
        &copies[0],
        "dense_lt output",
        "reference",
    )?;
    crate::backend::cuda::contracts::no_overlap(&out_view, &copies[1], "dense_lt output", "v_raw")?;
    crate::backend::cuda::contracts::no_overlap(input, &copies[0], "dense_lt input", "reference")?;
    crate::backend::cuda::contracts::no_overlap(input, &copies[1], "dense_lt input", "v_raw")?;
    Ok(out_view)
}

impl Dit {
    #[cfg(feature = "cuda")]
    fn qualify_projections(&self, blas: &Blas, table: &AdalnTable) -> Result<()> {
        let work = &self.work;
        let stream = blas.stream();
        let block = self
            .blocks
            .iter()
            .chain(&self.refiners)
            .find(|b| b.storage.is_some())
            .context("MiniMax dense setup requires a resident published block")?;
        let qualify = |role: usize,
                       rows: usize,
                       activation: (&CudaSlice<bf16>, usize),
                       output: Tensor<bf16, 2>|
         -> Result<()> {
            let BlockLinear::Dense { weight, .. } = block.linears[role] else {
                bail!("MiniMax qualification expected a dense projection");
            };
            let width = weight.shape[0] as usize;
            let k = weight.shape[1] as usize;
            let input = rows_view(activation.0, stream, activation.1, rows, k, k)?;
            let copies = work.dense_comparison_views(stream, role, rows, width)?;
            let out_view = check_qualify_views(rows, &input, output, &copies)?;
            blas.bind_dense_projection(
                [weight, input, out_view],
                copies,
                &table.blocks,
                (role == FF_IN).then_some(work.rows % work.chunk),
                qualification_plan_family(blas.bf16_row_family(), role == FF_IN),
            )
        };
        let q = work.attn_rows_view(
            stream,
            work.q_raw_offset(),
            work.rows,
            work.v_raw.len() / work.rows,
        )?;
        qualify(Q, work.rows, (&work.normed, 0), q)?;
        qualify(FF_IN, work.chunk, (&work.normed, 0), work.hidden)?;
        let tail = work.rows % work.chunk;
        if tail > 0 {
            qualify(FF_IN, tail, (&work.normed, 0), work.hidden)?;
        }
        ensure!(
            work.rows > 0 && work.normed.len().is_multiple_of(work.rows),
            "attention-out rows"
        );
        let hidden = work.normed.len() / work.rows;
        let out = rows_view(&work.normed, stream, 0, work.rows, hidden, hidden)?;
        qualify(
            OUT,
            work.rows,
            (&work.attention_kv, work.q_raw_offset()),
            out,
        )?;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn new(
        d: &Device,
        blas: &mut Blas,
        spec: &H3Spec,
        layout: (usize, &crate::minimax_h3::PackedLayout, &AdalnTable),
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
                choose_single_video_dit(budget, args, bind_ffn, (hyperflow, placement, visits, 0))
            },
        )
    }

    pub(super) fn with_placement(
        (d, blas, budget): (&Device, &mut Blas, &mut H3Budget),
        spec: &H3Spec,
        (rank, layout, table): (usize, &crate::minimax_h3::PackedLayout, &AdalnTable),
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
            &crate::minimax_h3::rotary_table(spec, layout),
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

        let sizing = dense_sizing(base.manifest, spec.layers, base.fp16_weights)?;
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
        let ffn_profile = FfnBlockProfile::from_manifest(spec, base.manifest, r, &d.info)?;
        let workers =
            dense_supply_workers(&base.reader.dir, base.manifest, runtime.as_deref())?.workers;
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
                    sizing: &sizing,
                    charged_device: &table.full_charged_device,
                    charged_slots: &table.full_charged_slots,
                    owned,
                    workers,
                    rows: work_rows,
                },
                None => VideoPlacementArgs {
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
                let slot = match tier.as_ref().map(|tier| &tier.dense) {
                    Some(streaming) if streaming.plan.slots[layer].is_some() => Some((
                        streaming.pointer(layer, 0, bytes)?,
                        factors.as_slice(),
                        streaming.plan.slot_bytes,
                    )),
                    _ => None,
                };
                let block = match preloaded.remove(&layer) {
                    Some(linears) => BlockWeights::with_linears_ready::<false>(
                        s, spec, 0, &name, linears, &mut base, None,
                    )?,
                    None => BlockWeights::stored(s, spec, &name, &mut base, slot)?,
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
                },
                (d, budget),
                &mut base,
                selected,
                |layer| format!("transformer_blocks.{layer}"),
            )?;
            let resident_names = resident_block_names(
                sizing.layers.len(),
                tier.as_ref().map(|tier| &tier.dense.plan),
                |layer| format!("transformer_blocks.{layer}"),
            );
            let mut resident_storage = preload_resident_dense_storage(
                (d, budget),
                &base,
                &resident_names,
                &LINEAR_ROLES,
                "dit-resident",
            )?;
            let mut blocks = Vec::with_capacity(spec.layers);
            for (layer, &bytes) in sizing.layers.iter().enumerate() {
                let name = format!("transformer_blocks.{layer}");
                let slot = match tier.as_ref().map(|tier| &tier.dense) {
                    Some(streaming) if streaming.plan.slots[layer].is_some() => {
                        Some(streaming.pointer(layer, 0, bytes)?)
                    }
                    _ => None,
                };
                blocks.push(match slot {
                    Some(slot) => BlockWeights::streamed::<true>(
                        s,
                        spec,
                        r,
                        &name,
                        slot,
                        &mut base,
                        lora.as_mut(),
                    )?,
                    None => match resident_storage.remove(&layer) {
                        Some((layout, storage)) => {
                            let at = pointer(&storage, s);
                            let mut weights = BlockWeights::with_linears::<true>(
                                s,
                                spec,
                                r,
                                &name,
                                (at, &layout),
                                &mut base,
                                lora.as_mut(),
                            )?;
                            weights.storage = Some(storage);
                            weights
                        }
                        None => BlockWeights::resident::<true>(
                            s,
                            spec,
                            r,
                            &name,
                            &mut base,
                            lora.as_mut(),
                        )?,
                    },
                });
            }
            (tier, blocks)
        };
        let vision = cubin::module(s.context(), "vision_ops")?;
        let vision_ops = Arc::clone(&vision);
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
            bias: vision.load_function("vision_bias_f32")?,
            input_placement: vision.load_function("bias_place_half")?,
            vision_ops,
            euler: cubin::module(s.context(), "flow")?.load_function("euler_blend_f32")?,
            video,
            audio,
            #[cfg(test)]
            trace: None,
            #[cfg(test)]
            trace_gate: None,
            #[cfg(test)]
            refiner_trace: None,
        };
        #[cfg(feature = "cuda")]
        if !hyperflow && !d.info.arch.fp16_stored_half() {
            dit.qualify_projections(blas, table)?;
        }
        #[cfg(not(feature = "cuda"))]
        let _ = table;
        Ok(dit)
    }

    /// `x = r * x + (1 - r) * (x + (1 - t) * v)` over `count` F32 latents at element `offset` of `x`, from grid
    /// points `k` and `k + 1`.
    pub(super) fn euler(
        &self,
        s: &Arc<CudaStream>,
        (x, offset, count): (&CudaSlice<f32>, usize, usize),
        v: &CudaSlice<f32>,
        grid: &crate::minimax_h3::Schedule,
        k: usize,
    ) -> Result<()> {
        ensure!(
            v.len() == count && offset + count <= x.len(),
            "Euler extent"
        );
        let step = 1.0f32 - grid.timesteps[k];
        let ratio = grid.sigmas[k + 1] / grid.sigmas[k];
        unsafe {
            s.launch_builder(&self.euler)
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
        (video_grid, audio_grid): (&crate::minimax_h3::Schedule, &crate::minimax_h3::Schedule),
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
                (&self.vision_ops, "vision_ops"),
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
            &self.input_placement,
            &self.scratch,
            &self.proj_in[1],
            &self.x,
            [video_rows, r.condition, r.text, r.video_start],
            (c.kernels.fp16_store, &self.vision_ops),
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
            &self.input_placement,
            &self.scratch,
            &self.audio_proj_in[1],
            &self.x,
            [r.audio, 0, 0, r.audio_start],
            (c.kernels.fp16_store, &self.vision_ops),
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
            if let Some(tier) = self.tier.as_mut() {
                tier.ready()?.begin(layer, s)?;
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
            if spec.is_hyperflow()? {
                block_forward_tail::<false>(
                    c,
                    &mut self.flash,
                    &self.blocks[layer],
                    &conditioning,
                    &mut self.x,
                    &mut self.work,
                    tail,
                )?;
            } else {
                block_forward_tail::<true>(
                    c,
                    &mut self.flash,
                    &self.blocks[layer],
                    &conditioning,
                    &mut self.x,
                    &mut self.work,
                    tail,
                )?;
            }
            if let Some(tier) = self.tier.as_mut() {
                tier.ready()?.end(layer, s)?;
            }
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
            &self.bias,
            [&self.proj_out[0], &self.proj_out[1]],
            head_rows.view(r.video_start, generated)?,
            (&self.video, generated),
        )?;
        projection_from_view(
            c.s,
            c.blas,
            &self.bias,
            [&self.audio_proj_out[0], &self.audio_proj_out[1]],
            head_rows.view(r.audio_start, r.audio)?,
            (&self.audio, r.audio),
        )?;
        fp16_batch.finish(s)?;
        Ok(())
    }
}

/// One image evaluation: patchified image rows `[image rows, 96]` in F32 (references first), text states
/// `[text rows, text_dim]` in BF16, and the AdaLN pair and timestep of every packed row.
pub(crate) struct ImageStepInputs<'a> {
    pub image: &'a CudaSlice<f32>,
    pub text: &'a CudaSlice<bf16>,
    pub row_pairs: &'a CudaSlice<u32>,
    pub row_timesteps: &'a CudaSlice<u32>,
}

/// Image transformer over one `[text | reference | generated]` layout. No audio projection and no LoRA. Six F32
/// `pdd_proj_out` heads; head `k` is evaluation `k`. The block matrices are placed by `DensePlacement`.
pub(super) struct ImageWide {
    pub(super) x: CudaSlice<f32>,
    #[cfg(feature = "cuda")]
    text: CudaSlice<f32>,
    /// `[max_abs, alpha, beta]`. Beta stays 0.
    #[cfg(feature = "cuda")]
    scale: CudaSlice<f32>,
}

impl ImageWide {
    fn device_bytes(&self) -> usize {
        #[cfg(feature = "cuda")]
        {
            (self.x.len() + self.text.len() + self.scale.len()) * 4
        }
        #[cfg(not(feature = "cuda"))]
        {
            self.x.len() * 4
        }
    }
}

pub(crate) struct ImageDit {
    text_rows: usize,
    image_rows: usize,
    reference_rows: usize,
    row_width: usize,
    pub(super) wide: Option<ImageWide>,
    proj_in: [CudaSlice<f32>; 2],
    heads: Vec<[CudaSlice<f32>; 2]>,
    context: [CudaSlice<bf16>; 2],
    final_norm: CudaSlice<bf16>,
    pub(super) norm_out: CudaSlice<bf16>,
    refiners: Vec<BlockWeights>,
    pub(super) blocks: Vec<BlockWeights>,
    pub(super) tier: Option<DenseTier>,
    pub(crate) ffn_plan: FfnPlan,
    #[cfg(test)]
    pub(super) placement: PlacementFacts,
    pub(super) rotary: CudaSlice<bf16>,
    pub(super) x: CudaSlice<bf16>,
    pub(super) work: BlockWork,
    flash: Flash,
    text: CudaSlice<bf16>,
    pub(super) text_work: BlockWork,
    text_flash: Flash,
    scratch: CudaSlice<f32>,
    /// Velocity of every image row, `[image rows, 96]`, references first.
    pub velocity: CudaSlice<f32>,
    bias: crate::backend::gpu::CudaFunction,
    input_placement: crate::backend::gpu::CudaFunction,
    vision_ops: Arc<CudaModule>,
    euler: crate::backend::gpu::CudaFunction,
}

type ImageCaptured<'a> = (Option<&'a mut Vec<Vec<f32>>>, Option<&'a [Vec<f32>]>);

impl ImageDit {
    pub(crate) fn new(
        (d, blas, budget): (&Device, &mut Blas, &mut H3Budget),
        (spec, image): (&H3Spec, &ImageSpec),
        layout: &ImageLayout,
        (dir, manifest): (&Path, &TensorManifest),
        (placement, visits, low_precision_attention): (Placement, usize, bool),
    ) -> Result<Self> {
        let sample_transient = layout.image_indices.len() * image.row_width() * 4
            + layout.text_indices.len() * spec.text_dim * 2
            + layout.rows() * 2 * std::mem::size_of::<u32>();
        Self::with_placement(
            (d, blas, budget),
            (spec, image),
            layout,
            (dir, manifest),
            (visits, low_precision_attention),
            &mut |budget, args, bind_ffn| {
                choose_single_image_dit(
                    budget,
                    args,
                    bind_ffn,
                    (placement, visits, sample_transient),
                )
            },
        )
    }

    pub(super) fn resident(
        (d, blas, budget): (&Device, &mut Blas, &mut H3Budget),
        specs: (&H3Spec, &ImageSpec),
        layout: &ImageLayout,
        source: (&Path, &TensorManifest),
        (visits, low_precision_attention): (usize, bool),
        choose: &mut ImagePlacementChooser<'_>,
    ) -> Result<Self> {
        Self::with_placement(
            (d, blas, budget),
            specs,
            layout,
            source,
            (visits, low_precision_attention),
            choose,
        )
    }

    fn with_placement(
        (d, blas, budget): (&Device, &mut Blas, &mut H3Budget),
        (spec, image): (&H3Spec, &ImageSpec),
        layout: &ImageLayout,
        (dir, manifest): (&Path, &TensorManifest),
        (visits, low_precision_attention): (usize, bool),
        choose: &mut ImagePlacementChooser<'_>,
    ) -> Result<Self> {
        ensure!(
            image.to_h3_spec() == *spec,
            "image block geometry differs from the image spec"
        );
        let s = &d.stream;
        let text_rows = layout.text_indices.len();
        let image_rows = layout.image_indices.len();
        let rows = layout.rows();
        let reference_rows = layout.reference_rows;
        ensure!(
            text_rows > 0
                && image_rows > reference_rows
                && text_rows + image_rows == rows
                && layout
                    .text_indices
                    .iter()
                    .enumerate()
                    .all(|(i, &row)| row as usize == i)
                && layout
                    .image_indices
                    .iter()
                    .enumerate()
                    .all(|(i, &row)| row as usize == text_rows + i),
            "image layout is not [text | reference | generated]"
        );
        let mut base = Source::new(dir, manifest, d.info.arch.fp16_stored_half());
        let (h, row_width) = (spec.hidden, image.row_width());
        let proj_in = [
            base.tensor(s, "proj_in.weight", h * row_width)?,
            base.tensor(s, "proj_in.bias", h)?,
        ];
        let mut heads = Vec::with_capacity(image.pdd_heads);
        for head in 0..image.pdd_heads {
            let name = format!("pdd_proj_out.{head}");
            heads.push([
                base.tensor(s, &format!("{name}.weight"), row_width * h)?,
                base.tensor(s, &format!("{name}.bias"), row_width)?,
            ]);
        }
        let context = [
            base.tensor(s, "context_embedder.weight", h * spec.text_dim)?,
            base.tensor(s, "context_embedder.bias", h)?,
        ];
        let final_norm = base.tensor(s, "token_refiner.final_norm.weight", h)?;
        let norm_out = base.tensor(s, "norm_out.norm.weight", h)?;
        let refiners = (0..spec.refiner_layers)
            .map(|i| {
                BlockWeights::resident::<false>(
                    s,
                    spec,
                    0,
                    &format!("token_refiner.refiner_blocks.{i}"),
                    &mut base,
                    None,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let wide_residual = d.info.arch.fp16_stored_half();
        if !wide_residual {
            blas.prepare_biased(
                u32::try_from(text_rows)?,
                u32::try_from(h)?,
                u32::try_from(spec.text_dim)?,
                vector(&context[1], s)?,
                LinearBiasMode::BeforeOutputRound,
            )?;
        }
        let ws_before = blas.workspace_bytes();
        let mut work = BlockWork::new(s, spec, 0, rows)?;
        work.prepare::<false>(blas, spec)?;
        let mut text_work = BlockWork::new(s, spec, 0, text_rows)?;
        text_work.prepare::<false>(blas, spec)?;
        let ws_growth = blas.workspace_bytes().saturating_sub(ws_before);
        let wide_storage = if wide_residual {
            work.wide = Some(s.alloc_zeros::<f32>(rows * h)?);
            text_work.wide = Some(s.alloc_zeros::<f32>(text_rows * h)?);
            Some(ImageWide {
                x: s.alloc_zeros::<f32>(rows * h)?,
                #[cfg(feature = "cuda")]
                text: s.alloc_zeros::<f32>(text_rows * h)?,
                #[cfg(feature = "cuda")]
                scale: s.alloc_zeros::<f32>(3)?,
            })
        } else {
            None
        };
        let flash = Flash::new(s.clone(), rows, spec.heads, spec.heads, spec.head_dim)?
            .with_full_single_probability()?;
        let text_flash = Flash::new(s.clone(), text_rows, spec.heads, spec.heads, spec.head_dim)?
            .with_full_single_probability()?;
        let x = s.alloc_zeros::<bf16>(if wide_residual { 0 } else { rows * h })?;
        let text = s.alloc_zeros::<bf16>(if wide_residual { 0 } else { text_rows * h })?;
        let scratch = s.alloc_zeros::<f32>(image_rows * h)?;
        let velocity = s.alloc_zeros::<f32>(image_rows * row_width)?;
        let rotary = upload_runtime_half(
            s,
            d.info.arch.fp16_stored_half(),
            "image_rotary",
            &rotary_rows(spec.rope_freq_dim, spec.rope_theta, &layout.position_ids),
        )?;
        let fixed_non_ffn = (proj_in[0].len()
            + proj_in[1].len()
            + heads
                .iter()
                .map(|head| head[0].len() + head[1].len())
                .sum::<usize>()
            + scratch.len()
            + velocity.len())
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
            + wide_storage.as_ref().map_or(0, ImageWide::device_bytes)
            + work.non_ffn_device_bytes()
            + text_work.device_bytes()
            + flash.allocated_bytes()
            + text_flash.allocated_bytes()
            + ws_growth;
        budget.charge_device("image_dit_fixed", fixed_non_ffn)?;
        budget.charge_device("image_dit_initial_ffn", work.ffn_device_bytes())?;
        charge_low_precision_attention(
            budget,
            &d.info.arch,
            work.rows,
            spec.heads,
            low_precision_attention,
        )?;
        let sizing = dense_sizing(manifest, spec.layers, base.fp16_weights)?;
        let owned =
            spec.layers * 2 * (2 * h + 2 * spec.head_dim) + sizing.staging + sizing.transient;
        let name = |layer| format!("transformer_blocks.{layer}");
        let ffn_profile = FfnBlockProfile::from_manifest(spec, manifest, 0, &d.info)?;
        let workers =
            dense_supply_workers(&base.reader.dir, base.manifest, blas.runtime())?.workers;
        let (plan, dit_workers, bound_ffn, placement_facts) = {
            let mut bind_ffn = |budget: &mut H3Budget, later: usize| -> Result<BoundFfn> {
                let ffn_budget = budget.device_available_after("image_ffn", later)?;
                let choices = work.ffn_choices::<false>(blas, spec, &ffn_profile, ffn_budget)?;
                let plan = FfnPlan::select(&choices, ffn_budget)?;
                let ws_before = blas.workspace_bytes();
                let ffn_before = work.ffn_device_bytes();
                blas.bind_workspace(plan.workspace)?;
                let residual = match &wide_storage {
                    Some(wide) => (
                        pointer(&wide.x, s),
                        wide.x.len().checked_mul(4).context("residual bytes")?,
                    ),
                    None => (
                        pointer(&x, s),
                        x.len().checked_mul(2).context("residual bytes")?,
                    ),
                };
                work.bind_ffn::<false>((s, blas), (spec, &ffn_profile), plan, residual)?;
                s.synchronize()?;
                let before_charged = if ffn_before == 0 {
                    0
                } else {
                    stored_allocation_bytes(ffn_before, budget.device_granularity)?
                };
                budget.release_device(before_charged)?;
                budget.charge_device("image_ffn", work.ffn_device_bytes())?;
                budget.charge_device(
                    "image_ffn_workspace",
                    blas.workspace_bytes().saturating_sub(ws_before),
                )?;
                Ok(BoundFfn {
                    rows,
                    plan,
                    workspace_budget: ffn_budget,
                })
            };
            let args = ImagePlacementArgs {
                sizing: &sizing,
                owned,
                workers,
                rows,
            };
            choose(budget, &args, &mut bind_ffn)?
        };
        #[cfg(not(test))]
        let _ = placement_facts;
        let tier = bind_layers(
            StageLayers {
                component: "dit",
                source_layers: &sizing.source_layers,
                roles: &LINEAR_ROLES,
                visits: Some(visits),
                workers: dit_workers,
            },
            (d, budget),
            &mut base,
            plan,
            name,
        )?;
        let mut blocks = Vec::with_capacity(spec.layers);
        for (layer, &bytes) in sizing.layers.iter().enumerate() {
            let name = format!("transformer_blocks.{layer}");
            let slot = match tier.as_ref().map(|tier| &tier.dense) {
                Some(streaming) if streaming.plan.slots[layer].is_some() => {
                    Some(streaming.pointer(layer, 0, bytes)?)
                }
                _ => None,
            };
            blocks.push(match slot {
                Some(slot) => {
                    BlockWeights::streamed::<false>(s, spec, 0, &name, slot, &mut base, None)?
                }
                None => BlockWeights::resident::<false>(s, spec, 0, &name, &mut base, None)?,
            });
        }
        s.synchronize()?;
        let vision = cubin::module(s.context(), "vision_ops")?;
        let vision_ops = Arc::clone(&vision);
        require_resident_norms(s, &blocks, &norm_out, h)?;
        #[cfg(feature = "cuda")]
        if wide_residual {
            blas.prepare_biased_f32(
                u32::try_from(text_rows)?,
                u32::try_from(h)?,
                u32::try_from(spec.text_dim)?,
                vector(&context[1], s)?,
            )?;
            text_work.prepare_wide(blas, spec)?;
        }
        Ok(Self {
            text_rows,
            image_rows,
            reference_rows,
            row_width,
            wide: wide_storage,
            proj_in,
            heads,
            context,
            final_norm,
            norm_out,
            refiners,
            blocks,
            tier,
            ffn_plan: bound_ffn.plan,
            #[cfg(test)]
            placement: placement_facts,
            rotary,
            x,
            work,
            flash,
            text,
            text_work,
            text_flash,
            scratch,
            velocity,
            bias: vision.load_function("vision_bias_f32")?,
            input_placement: vision.load_function("bias_place_half")?,
            vision_ops,
            euler: cubin::module(s.context(), "flow")?.load_function("euler_blend_f32")?,
        })
    }

    pub(crate) fn sample_host(
        &mut self,
        context: &BlockContext<'_>,
        modulation: (&AdalnTable, &AdalnPlan),
        schedule: &ImageSchedule,
        (rows, text): (&[f32], &[bf16]),
        captured: ImageCaptured<'_>,
    ) -> Result<Vec<f32>> {
        let mut image_rows = context.s.clone_htod(rows)?;
        let text = context.s.clone_htod(text)?;
        self.sample(
            context,
            modulation,
            schedule,
            &mut image_rows,
            &text,
            captured,
        )?;
        let out = context.s.clone_dtoh(&image_rows)?;
        ensure!(
            out.len() == rows.len() && out.iter().all(|v| v.is_finite()),
            "non-finite image sample"
        );
        Ok(out)
    }

    /// `x = r * x + (1 - r) * (x + sigma * v)` on the generated image rows. Reference rows stay put.
    pub(super) fn euler(
        &self,
        s: &Arc<CudaStream>,
        image: &CudaSlice<f32>,
        schedule: &ImageSchedule,
        k: usize,
    ) -> Result<()> {
        let width = self.row_width;
        let offset = self.reference_rows * width;
        let count = (self.image_rows - self.reference_rows) * width;
        ensure!(
            k + 1 < schedule.sigmas.len()
                && offset + count <= image.len()
                && offset + count <= self.velocity.len(),
            "image Euler extent"
        );
        let sigma = schedule.sigmas[k];
        let sigma_next = schedule.sigmas[k + 1];
        ensure!(sigma > 0.0 && sigma_next >= 0.0, "image sigma {sigma}");
        let ratio = sigma_next / sigma;
        unsafe {
            s.launch_builder(&self.euler)
                .arg(&(pointer(image, s) + 4 * offset as u64))
                .arg(&(pointer(&self.velocity, s) + 4 * offset as u64))
                .arg(&(count as u64))
                .arg(&sigma)
                .arg(&ratio)
                .arg(&(1.0f32 - ratio))
                .launch(flat(count))?;
        }
        Ok(())
    }

    /// One evaluation. Head `head` writes the velocity of every image row into `self.velocity`.
    pub(crate) fn step(
        &mut self,
        c: &BlockContext<'_>,
        adaln: &AdalnTable,
        (pairs, timesteps): (u32, u32),
        head: usize,
        inputs: &ImageStepInputs<'_>,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        if self.wide.is_some() {
            return self.step_wide(c, adaln, (pairs, timesteps), head, inputs);
        }
        #[cfg(not(feature = "cuda"))]
        if self.wide.is_some() {
            bail!("sm75 F32 residual is CUDA-only");
        }
        if let Some(tier) = self.tier.as_mut() {
            tier.ready()?;
        }
        let (s, spec) = (c.s, c.spec);
        let h = spec.hidden;
        let (text_rows, image_rows, rows) = (
            self.text_rows,
            self.image_rows,
            self.text_rows + self.image_rows,
        );
        ensure!(
            head < self.heads.len()
                && inputs.image.len() == image_rows * self.row_width
                && inputs.text.len() == text_rows * spec.text_dim
                && inputs.row_pairs.len() == rows
                && inputs.row_timesteps.len() == rows,
            "image evaluation inputs differ from the layout"
        );
        let fp16_batch = Fp16StoreBatch::begin(c.kernels.fp16_store, s, "image_step")?;
        fp16_batch.arm(
            s,
            &[
                (&c.kernels.norm_module, "norm"),
                (&c.kernels.act_module, "act"),
                (&c.kernels.modulate_module, "modulate"),
                (&self.vision_ops, "vision_ops"),
            ],
        )?;
        c.blas.linear_biased(
            matrix(&self.context[0], s, h, spec.text_dim)?,
            vector(&self.context[1], s)?,
            matrix(inputs.text, s, text_rows, spec.text_dim)?,
            &mut TensorMut(matrix(&self.text, s, text_rows, h)?),
            LinearBiasMode::BeforeOutputRound,
        )?;
        for refiner in &self.refiners {
            block_forward::<false>(
                c,
                &mut self.text_flash,
                refiner,
                &Conditioning::Plain,
                &mut self.text,
                &mut self.text_work,
            )?;
        }
        c.kernels.rms_norm_f32(
            s,
            NormRows {
                input: pointer(&self.text, s),
                weight: pointer(&self.final_norm, s),
                output: pointer(&self.x, s),
                rows: text_rows,
                dim: h,
                threads: HIDDEN_NORM_THREADS,
                eps: spec.final_norm_eps,
            },
        )?;
        projection_product(
            s,
            c.blas,
            &self.proj_in,
            (inputs.image, 0),
            (&self.scratch, image_rows),
        )?;
        place_projection(
            s,
            &self.input_placement,
            &self.scratch,
            &self.proj_in[1],
            &self.x,
            [image_rows, 0, 0, text_rows],
            (c.kernels.fp16_store, &self.vision_ops),
        )?;
        let block_rows = 6 * h * pairs as usize;
        let head_rows = HeadRows::new(
            pointer(&self.scratch, s),
            self.scratch.len(),
            rows,
            text_rows,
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
            if let Some(tier) = self.tier.as_mut() {
                tier.ready()?.begin(layer, s)?;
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
            block_forward_tail::<false>(
                c,
                &mut self.flash,
                &self.blocks[layer],
                &Conditioning::Modulated {
                    rotary: &self.rotary,
                    modulation: &modulation,
                },
                &mut self.x,
                &mut self.work,
                tail,
            )?;
            if let Some(tier) = self.tier.as_mut() {
                tier.ready()?.end(layer, s)?;
            }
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
                rows,
                dim: h,
                eps: spec.final_norm_eps,
            };
            c.kernels.terminal_norm(s, &norm, head_rows, false)?;
        }
        projection(
            c.s,
            c.blas,
            &self.bias,
            &self.heads[head],
            (&self.scratch, 0),
            (&self.velocity, image_rows),
        )?;
        fp16_batch.finish(s)?;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn step_wide(
        &mut self,
        c: &BlockContext<'_>,
        adaln: &AdalnTable,
        (pairs, timesteps): (u32, u32),
        head: usize,
        inputs: &ImageStepInputs<'_>,
    ) -> Result<()> {
        if let Some(tier) = self.tier.as_mut() {
            tier.ready()?;
        }
        let (s, spec) = (c.s, c.spec);
        let h = spec.hidden;
        let (text_rows, image_rows, rows) = (
            self.text_rows,
            self.image_rows,
            self.text_rows + self.image_rows,
        );
        ensure!(
            head < self.heads.len()
                && inputs.image.len() == image_rows * self.row_width
                && inputs.text.len() == text_rows * spec.text_dim
                && inputs.row_pairs.len() == rows
                && inputs.row_timesteps.len() == rows,
            "image evaluation inputs differ from the layout"
        );
        let fp16_batch = Fp16StoreBatch::begin(c.kernels.fp16_store, s, "image_step")?;
        fp16_batch.arm(
            s,
            &[
                (&c.kernels.norm_module, "norm"),
                (&c.kernels.act_module, "act"),
                (&c.kernels.modulate_module, "modulate"),
                (&self.vision_ops, "vision_ops"),
            ],
        )?;
        let (text_residual, packed, scale) = {
            let wide = self.wide.as_ref().context("sm75 F32 residual")?;
            (
                pointer(&wide.text, s),
                pointer(&wide.x, s),
                pointer(&wide.scale, s),
            )
        };
        let arm = |work: &mut BlockWork, residual: u64| -> Result<()> {
            let out = pointer(work.wide.as_ref().context("sm75 F32 output buffer")?, s);
            work.wide_launch = Some(WideResidual {
                x: residual,
                out,
                max_abs: scale,
                alpha: scale + 4,
                beta: scale + 8,
            });
            Ok(())
        };
        arm(&mut self.text_work, text_residual)?;
        c.blas.linear_biased_f32(
            matrix(&self.context[0], s, h, spec.text_dim)?,
            vector(&self.context[1], s)?,
            matrix(inputs.text, s, text_rows, spec.text_dim)?,
            &mut TensorMut(f32_matrix(text_residual, text_rows, h)?),
        )?;
        for refiner in &self.refiners {
            block_forward::<false>(
                c,
                &mut self.text_flash,
                refiner,
                &Conditioning::Plain,
                &mut self.text,
                &mut self.text_work,
            )?;
        }
        c.kernels.rms_f32_store(
            s,
            NormRows {
                input: text_residual,
                weight: pointer(&self.final_norm, s),
                output: packed,
                rows: text_rows,
                dim: h,
                threads: HIDDEN_NORM_THREADS,
                eps: spec.final_norm_eps,
            },
        )?;
        projection_product(
            s,
            c.blas,
            &self.proj_in,
            (inputs.image, 0),
            (&self.scratch, image_rows),
        )?;
        let wide = self.wide.as_ref().context("sm75 F32 residual")?;
        ensure!(rows <= wide.x.len() / h, "wide input projection extent");
        let dst = packed + 4 * (text_rows * h) as u64;
        projection_bias(
            s,
            &self.bias,
            &self.proj_in[1],
            &self.scratch,
            dst,
            image_rows,
        )?;
        arm(&mut self.work, packed)?;
        let block_rows = 6 * h * pairs as usize;
        let head_rows = HeadRows::new(
            pointer(&self.scratch, s),
            self.scratch.len(),
            rows,
            text_rows,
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
            if let Some(tier) = self.tier.as_mut() {
                tier.ready()?.begin(layer, s)?;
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
            block_forward_tail::<false>(
                c,
                &mut self.flash,
                &self.blocks[layer],
                &Conditioning::Modulated {
                    rotary: &self.rotary,
                    modulation: &modulation,
                },
                &mut self.x,
                &mut self.work,
                tail,
            )?;
            if let Some(tier) = self.tier.as_mut() {
                tier.ready()?.end(layer, s)?;
            }
        }
        if !fused_norm_out {
            ensure!(
                adaln.norm_out.len() == timesteps as usize * 2 * h,
                "output-norm table extent"
            );
            let table = pointer(&adaln.norm_out, s);
            let norm = GatedAddRms {
                x: packed,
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
                rows,
                dim: h,
                eps: spec.final_norm_eps,
            };
            c.kernels.terminal_norm(s, &norm, head_rows, true)?;
        }
        projection(
            c.s,
            c.blas,
            &self.bias,
            &self.heads[head],
            (&self.scratch, 0),
            (&self.velocity, image_rows),
        )?;
        fp16_batch.finish(s)?;
        Ok(())
    }

    /// Six published evaluations. `image` is updated in place on the generated rows; reference rows stay put.
    /// `captured.0`, when present, receives the generated rows after each Euler update.
    /// `captured.1`, when present, replaces `image` before evaluation k.
    pub(crate) fn sample(
        &mut self,
        c: &BlockContext<'_>,
        adaln: (&AdalnTable, &AdalnPlan),
        schedule: &ImageSchedule,
        image: &mut CudaSlice<f32>,
        text: &CudaSlice<bf16>,
        captured: ImageCaptured<'_>,
    ) -> Result<()> {
        let (mut trace, entering) = captured;
        let (table, plan) = adaln;
        ensure!(
            self.work.chunk == self.ffn_plan.chunk,
            "bound image FFN plan chunk {} differs from work chunk {}",
            self.ffn_plan.chunk,
            self.work.chunk
        );
        let s = c.s;
        ensure!(
            plan.row_pairs.len() == schedule.timesteps.len()
                && schedule.sigmas.len() == schedule.timesteps.len() + 1,
            "image plan and schedule differ"
        );
        if let Some(steps) = trace.as_deref() {
            ensure!(steps.is_empty(), "image step trace is not empty");
        }
        if let Some(steps) = entering {
            ensure!(
                steps.len() == plan.row_pairs.len()
                    && steps.iter().all(|rows| {
                        rows.len() == image.len() && rows.iter().all(|value| value.is_finite())
                    }),
                "image entering rows"
            );
        }
        let counts = (
            u32::try_from(plan.pairs.len())?,
            u32::try_from(plan.timesteps.len())?,
        );
        let rows = self.text_rows + self.image_rows;
        validate_step_indices(&plan.row_pairs, &plan.row_timesteps, rows)?;
        let mut row_pairs = s.alloc_zeros::<u32>(rows)?;
        let mut row_timesteps = s.alloc_zeros::<u32>(rows)?;
        for k in 0..plan.row_pairs.len() {
            if let Some(steps) = entering {
                s.memcpy_htod(&steps[k], image)?;
            }
            s.memcpy_htod(&plan.row_pairs[k], &mut row_pairs)?;
            s.memcpy_htod(&plan.row_timesteps[k], &mut row_timesteps)?;
            self.step(
                c,
                table,
                counts,
                k,
                &ImageStepInputs {
                    image,
                    text,
                    row_pairs: &row_pairs,
                    row_timesteps: &row_timesteps,
                },
            )?;
            self.euler(s, image, schedule, k)?;
            if let Some(steps) = trace.as_deref_mut() {
                let width = self.row_width;
                let offset = self.reference_rows * width;
                let count = (self.image_rows - self.reference_rows) * width;
                let full = s.clone_dtoh(image)?;
                ensure!(offset + count <= full.len(), "image step trace extent");
                let rows = full[offset..offset + count].to_vec();
                ensure!(rows.iter().all(|v| v.is_finite()), "non-finite image step");
                steps.push(rows);
            }
        }
        s.synchronize()?;
        Ok(())
    }
}

pub(super) fn validate_step_indices(
    row_pairs: &[Vec<u32>],
    row_timesteps: &[Vec<u32>],
    rows: usize,
) -> Result<()> {
    ensure!(
        row_pairs.len() == row_timesteps.len(),
        "step index table counts differ"
    );
    for (step, (pairs, timesteps)) in row_pairs.iter().zip(row_timesteps).enumerate() {
        ensure!(
            pairs.len() == rows && timesteps.len() == rows,
            "step {step} index extent differs from layout rows {rows}"
        );
    }
    Ok(())
}

/// Roles of a Qwen3-VL decoder layer's matrices in manifest name order; `mlp.gate_proj` and `mlp.up_proj` are
/// adjacent, so one `[2 * ffn, hidden]` view projects both.
pub(super) const TEXT_ROLES: [&str; 7] = [
    "mlp.down_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_proj.weight",
    "self_attn.v_proj.weight",
];

/// One Qwen3-VL decoder layer: matrices as views into `storage` or a dense streaming slot, norms owned.
pub(crate) struct TextLayer {
    input_norm: CudaSlice<bf16>,
    post_norm: CudaSlice<bf16>,
    q_norm: CudaSlice<bf16>,
    k_norm: CudaSlice<bf16>,
    q: Tensor<bf16, 2>,
    k: Tensor<bf16, 2>,
    v: Tensor<bf16, 2>,
    o: Tensor<bf16, 2>,
    gate_up: Tensor<bf16, 2>,
    down: Tensor<bf16, 2>,
    storage: Option<CudaSlice<bf16>>,
}

impl TextLayer {
    fn new(
        s: &Arc<CudaStream>,
        block: &str,
        (hidden, head_dim): (usize, usize),
        slot: Option<u64>,
        preloaded: Option<(MatrixLayout, CudaSlice<bf16>)>,
        base: &mut Source<'_>,
    ) -> Result<Self> {
        let (layout, at, storage) = match (slot, preloaded) {
            (Some(_), Some(_)) => bail!("{block}: streamed layer has resident storage"),
            (Some(at), None) => (
                matrix_layout(base.manifest, block, &TEXT_ROLES)?.0,
                at,
                None,
            ),
            (None, Some((layout, owned))) => (layout, pointer(&owned, s), Some(owned)),
            (None, None) => {
                let (layout, elements) = matrix_layout(base.manifest, block, &TEXT_ROLES)?;
                let mut owned = s.alloc_zeros::<bf16>(elements)?;
                for (role, (offset, shape)) in &layout {
                    let count = shape[0] as usize * shape[1] as usize;
                    base.fill(
                        s,
                        &format!("{block}.{role}"),
                        &mut owned.slice_mut(*offset..offset + count),
                    )?;
                }
                (layout, pointer(&owned, s), Some(owned))
            }
        };
        let view = |offset: usize, shape: [u32; 2]| unsafe {
            Tensor::new(
                at + 2 * offset as u64,
                shape,
                [u64::from(shape[1]), 1],
                2 * u64::from(shape[0]) * u64::from(shape[1]),
            )
        };
        let role = |name: &str| -> Result<Tensor<bf16, 2>> {
            let (offset, shape) = layout[name];
            view(offset, shape)
        };
        let (gate, gate_shape) = layout["mlp.gate_proj.weight"];
        let (up, up_shape) = layout["mlp.up_proj.weight"];
        ensure!(
            gate_shape == up_shape && up == gate + gate_shape[0] as usize * gate_shape[1] as usize,
            "{block}: gate and up projections are not adjacent"
        );
        let norm = |base: &mut Source<'_>, name: &str, n: usize| {
            base.tensor::<bf16>(s, &format!("{block}.{name}.weight"), n)
        };
        let mut layer = Self {
            input_norm: norm(base, "input_layernorm", hidden)?,
            post_norm: norm(base, "post_attention_layernorm", hidden)?,
            q_norm: norm(base, "self_attn.q_norm", head_dim)?,
            k_norm: norm(base, "self_attn.k_norm", head_dim)?,
            q: role("self_attn.q_proj.weight")?,
            k: role("self_attn.k_proj.weight")?,
            v: role("self_attn.v_proj.weight")?,
            o: role("self_attn.o_proj.weight")?,
            gate_up: view(gate, [2 * gate_shape[0], gate_shape[1]])?,
            down: role("mlp.down_proj.weight")?,
            storage: None,
        };
        layer.storage = storage;
        Ok(layer)
    }
}

/// Conditioner input over `rows` prompt rows: the BF16 input embeddings `[rows, hidden]` with the image rows already
/// spliced, the deepstack features added to the image rows after decoder layers `0..deepstack.len()`
/// (`[image rows, hidden]` each, image runs in order), the image runs as `(first row, rows)`, and the BF16 mRoPE
/// table `[rows, head_dim]` (cosines, then sines).
pub(crate) struct ConditionerInput<'a> {
    pub embeds: &'a [bf16],
    pub deepstack: &'a [CudaSlice<bf16>],
    pub runs: &'a [(usize, usize)],
    pub rope: &'a [bf16],
}

/// The Qwen3-VL conditioner text decoder: layers `0..layers.len()` of the published checkpoint, placed through
/// dense streaming; the output is the residual after the last layer (`hidden_states[layers]`). Activations are
/// allocated before the placement is derived; `media` bytes stay unplaced for the vision request.
pub(crate) struct Conditioner {
    hidden: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    ffn: usize,
    eps: f32,
    capacity: usize,
    layers: Vec<TextLayer>,
    pub(super) tier: Option<DenseTier>,
    kernels: BlockKernels,
    flash: Flash,
    x: CudaSlice<bf16>,
    normed: CudaSlice<bf16>,
    q: CudaSlice<bf16>,
    k: CudaSlice<bf16>,
    v: CudaSlice<bf16>,
    keys: CudaSlice<bf16>,
    values: CudaSlice<bf16>,
    attention: CudaSlice<bf16>,
    gate_up: CudaSlice<bf16>,
    gated: CudaSlice<bf16>,
    rope: CudaSlice<bf16>,
    fp16_rope: bool,
}

impl Conditioner {
    pub(in super::super) fn layer_sizes(
        manifest: &TensorManifest,
        layers: usize,
    ) -> Result<(Vec<usize>, usize)> {
        let mut bytes = vec![0usize; layers];
        let mut largest = 0usize;
        for entry in manifest.entries.values() {
            if let Some(layer) = entry.layer
                && entry.load
                && entry.shape.len() == 2
            {
                let layer = layer as usize;
                ensure!(layer < layers, "manifest loads decoder layer {layer}");
                bytes[layer] += entry.bytes;
                largest = largest.max(entry.bytes);
            }
        }
        Ok((bytes, largest))
    }

    pub(in super::super) fn resident_fixed_bytes(
        device: &Device,
        spec: &crate::model_spec::ModelSpec,
        (layers, capacity): (usize, usize),
    ) -> Result<usize> {
        let (hidden, d, ffn) = (
            spec.hidden as usize,
            spec.head_dim as usize,
            spec.intermediate as usize,
        );
        let heads = spec.q_heads as usize;
        let kv = spec.kv_heads as usize;
        let widths = 2 * hidden + d + 2 * heads * d + 4 * kv * d + 3 * ffn;
        let norm = layers * 2 * (2 * hidden + 2 * d);
        let flash = Flash::workspace(&device.stream, capacity, heads, d, capacity)?;
        capacity
            .checked_mul(2 * widths)
            .and_then(|n| n.checked_add(norm))
            .and_then(|n| n.checked_add(flash))
            .context("conditioner fixed device extent overflow")
    }

    pub(crate) fn new(
        (d, budget): (&Device, &mut H3Budget),
        spec: &crate::model_spec::ModelSpec,
        (layers, capacity, media): (usize, usize, usize),
        base: Source<'_>,
        placement: Placement,
        requests: usize,
        workers: usize,
    ) -> Result<Self> {
        Self::with_plan(
            (d, budget),
            spec,
            (layers, capacity, media),
            base,
            (placement, None),
            requests,
            workers,
        )
    }

    /// `workers` is the reader count of `base`'s directory's disk supply when no plan is given.
    pub(in super::super) fn with_plan(
        (d, budget): (&Device, &mut H3Budget),
        spec: &crate::model_spec::ModelSpec,
        (layers, capacity, media): (usize, usize, usize),
        mut base: Source<'_>,
        (placement, plan): (Placement, Option<(crate::prefill::DensePlacement, usize)>),
        requests: usize,
        workers: usize,
    ) -> Result<Self> {
        ensure!(
            spec.architecture == crate::model_spec::Architecture::Qwen3Vl
                && layers <= spec.layers.len(),
            "conditioner needs Qwen3-VL with at least {layers} decoder layers"
        );
        let s = &d.stream;
        let (hidden, head_dim, ffn) = (
            spec.hidden as usize,
            spec.head_dim as usize,
            spec.intermediate as usize,
        );
        let (q_heads, kv_heads) = (spec.q_heads as usize, spec.kv_heads as usize);
        let name = |layer: usize| format!("model.language_model.layers.{layer}");
        let (bytes, largest) = Self::layer_sizes(base.manifest, layers)?;
        let rows = |width: usize| s.alloc_zeros::<bf16>(capacity * width);
        let (x, normed, rope) = (rows(hidden)?, rows(hidden)?, rows(head_dim)?);
        let (q, attention) = (rows(q_heads * head_dim)?, rows(q_heads * head_dim)?);
        let (k, v) = (rows(kv_heads * head_dim)?, rows(kv_heads * head_dim)?);
        let (keys, values) = (rows(kv_heads * head_dim)?, rows(kv_heads * head_dim)?);
        let (gate_up, gated) = (rows(2 * ffn)?, rows(ffn)?);
        let flash = Flash::new(s.clone(), capacity, q_heads, kv_heads, head_dim)?;
        let owned = layers * 2 * (2 * hidden + 2 * head_dim);
        let visits = crate::prefill::placement_visits(1, requests)?;
        let one_shot = plan.is_none() && requests == 1;
        let tier = if let Some((plan, workers)) = plan {
            bind_layers(
                StageLayers {
                    component: "conditioner",
                    source_layers: &bytes,
                    roles: &TEXT_ROLES,
                    visits: Some(visits),
                    workers,
                },
                (d, budget),
                &mut base,
                plan,
                name,
            )?
        } else {
            let activations = (x.len()
                + normed.len()
                + rope.len()
                + q.len()
                + attention.len()
                + k.len()
                + v.len()
                + keys.len()
                + values.len()
                + gate_up.len()
                + gated.len())
                * 2
                + flash.allocated_bytes();
            budget.charge_device("conditioner_activations", activations)?;
            place_layers(
                "conditioner",
                (d, budget),
                &mut base,
                (&bytes, &bytes, largest, owned, media),
                (placement, visits, workers),
                name,
                &TEXT_ROLES,
            )?
        };
        let mut preloaded = if one_shot {
            let resident =
                resident_block_names(layers, tier.as_ref().map(|tier| &tier.dense.plan), name);
            preload_resident_dense_storage(
                (d, budget),
                &base,
                &resident,
                &TEXT_ROLES,
                "conditioner-resident",
            )?
        } else {
            BTreeMap::new()
        };
        let mut text_layers = Vec::with_capacity(layers);
        for (layer, &layer_bytes) in bytes.iter().enumerate() {
            let slot = match tier.as_ref().map(|tier| &tier.dense) {
                Some(streaming) if streaming.plan.slots[layer].is_some() => {
                    Some(streaming.pointer(layer, 0, layer_bytes)?)
                }
                _ => None,
            };
            text_layers.push(TextLayer::new(
                s,
                &name(layer),
                (hidden, head_dim),
                slot,
                preloaded.remove(&layer),
                &mut base,
            )?);
        }
        Ok(Self {
            hidden,
            q_heads,
            kv_heads,
            head_dim,
            ffn,
            eps: spec.rms_eps,
            capacity,
            layers: text_layers,
            tier,
            kernels: BlockKernels::new(d)?,
            flash,
            x,
            normed,
            q,
            k,
            v,
            keys,
            values,
            attention,
            gate_up,
            gated,
            rope,
            fp16_rope: d.info.arch.fp16_stored_half(),
        })
    }

    /// Binds the fixed GEMM plans of every decoder-layer shape at `rows`.
    pub(crate) fn prepare(&self, blas: &Blas, rows: usize) -> Result<()> {
        let (h, q, kv, f) = (
            self.hidden,
            self.q_heads * self.head_dim,
            self.kv_heads * self.head_dim,
            self.ffn,
        );
        for (output, input) in [(q, h), (kv, h), (h, q), (2 * f, h), (h, f)] {
            blas.prepare_fixed(
                u32::try_from(rows)?,
                u32::try_from(output)?,
                u32::try_from(input)?,
            )?;
        }
        Ok(())
    }

    /// Runs every decoder layer on `input` and returns the residual after layer `tap - 1` for each `tap`, in order.
    pub(crate) fn forward(
        &mut self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        input: &ConditionerInput<'_>,
        taps: &[usize],
    ) -> Result<Vec<Vec<bf16>>> {
        if let Some(tier) = self.tier.as_mut() {
            tier.ready()?;
        }
        let (h, d) = (self.hidden, self.head_dim);
        let (qw, kvw) = (self.q_heads * d, self.kv_heads * d);
        ensure!(
            !input.embeds.is_empty() && input.embeds.len().is_multiple_of(h),
            "embedding extent"
        );
        let rows = input.embeds.len() / h;
        ensure!(
            rows <= self.capacity,
            "{rows} rows exceed capacity {}",
            self.capacity
        );
        ensure!(input.rope.len() == rows * d, "mRoPE table extent");
        let image_rows: usize = input.runs.iter().map(|&(_, n)| n).sum();
        ensure!(
            input.runs.iter().all(|&(first, n)| first + n <= rows)
                && input.deepstack.len() <= self.layers.len()
                && input.deepstack.iter().all(|f| f.len() == image_rows * h),
            "image runs or deepstack features differ from the prompt"
        );
        ensure!(
            taps.iter()
                .all(|&tap| (1..=self.layers.len()).contains(&tap)),
            "taps outside 1..={}",
            self.layers.len()
        );
        s.memcpy_htod(input.embeds, &mut self.x.slice_mut(..rows * h))?;
        let mut converted_rope = Vec::new();
        let rope = if self.fp16_rope {
            converted_rope.extend_from_slice(input.rope);
            crate::tensors::bf16_table_to_runtime_half("conditioner_rope", &mut converted_rope)?;
            converted_rope.as_slice()
        } else {
            input.rope
        };
        s.memcpy_htod(rope, &mut self.rope.slice_mut(..rows * d))?;
        let rows_i = i32::try_from(rows)?;
        let linear = |weight: Tensor<bf16, 2>,
                      x: &CudaSlice<bf16>,
                      k: usize,
                      y: &CudaSlice<bf16>,
                      n: usize|
         -> Result<()> {
            blas.linear_typed(
                crate::op_contract::ExecutionPhase::Prefill,
                crate::backend::cuda::linear::LinearWeightRef::Bf16(weight),
                rows_view(x, s, 0, rows, k, k)?,
                &mut TensorMut(rows_view(y, s, 0, rows, n, n)?),
            )
        };
        let kernels = &self.kernels;
        let norm = |input: &CudaSlice<bf16>,
                    weight: &CudaSlice<bf16>,
                    output: &CudaSlice<bf16>,
                    (rows, dim, threads): (usize, usize, u32)|
         -> Result<()> {
            kernels.rms_norm(
                s,
                NormRows {
                    input: pointer(input, s),
                    weight: pointer(weight, s),
                    output: pointer(output, s),
                    rows,
                    dim,
                    threads,
                    eps: self.eps,
                },
            )
        };
        let residual = |residual: u64, update: u64, count: usize| -> Result<()> {
            kernels.prepare_fp16_store(s, &kernels.norm_module, "norm")?;
            unsafe {
                s.launch_builder(&kernels.residual)
                    .arg(&residual)
                    .arg(&update)
                    .arg(&i32::try_from(count)?)
                    .launch(flat(count / 8))?;
            }
            kernels.finish_fp16_store(s, &kernels.norm_module, "residual")
        };
        let mut tapped = Vec::with_capacity(taps.len());
        let fp16_batch = Fp16StoreBatch::begin(kernels.fp16_store, s, "text_encoder")?;
        fp16_batch.arm(
            s,
            &[(&kernels.norm_module, "norm"), (&kernels.act_module, "act")],
        )?;
        let x = pointer(&self.x, s);
        let normed = pointer(&self.normed, s);
        for (index, layer) in self.layers.iter().enumerate() {
            if let Some(tier) = self.tier.as_mut() {
                tier.ready()?.begin(index, s)?;
            }
            norm(
                &self.x,
                &layer.input_norm,
                &self.normed,
                (rows, h, HIDDEN_NORM_THREADS),
            )?;
            linear(layer.q, &self.normed, h, &self.attention, qw)?;
            linear(layer.k, &self.normed, h, &self.keys, kvw)?;
            linear(layer.v, &self.normed, h, &self.v, kvw)?;
            kernels.conditioner_qk(
                s,
                [
                    pointer(&self.attention, s),
                    pointer(&self.keys, s),
                    pointer(&self.v, s),
                ],
                [
                    pointer(&layer.q_norm, s),
                    pointer(&layer.k_norm, s),
                    pointer(&self.rope, s),
                ],
                [
                    pointer(&self.q, s),
                    pointer(&self.k, s),
                    pointer(&self.values, s),
                ],
                [rows, self.q_heads, self.kv_heads, d],
                self.eps,
            )?;
            self.flash.run(
                &self.q,
                qw,
                &self.k,
                &self.values,
                &mut self.attention,
                Shape {
                    rows,
                    start: 0,
                    q_heads: self.q_heads,
                    kv_heads: self.kv_heads,
                    capacity: rows,
                    head_dim: d,
                    causal: true,
                    window_left: None,
                },
            )?;
            linear(layer.o, &self.attention, qw, &self.normed, h)?;
            residual(x, normed, rows * h)?;
            norm(
                &self.x,
                &layer.post_norm,
                &self.normed,
                (rows, h, HIDDEN_NORM_THREADS),
            )?;
            linear(layer.gate_up, &self.normed, h, &self.gate_up, 2 * self.ffn)?;
            let (gate_up, gated) = (pointer(&self.gate_up, s), pointer(&self.gated, s));
            let cfg = ops::silu_mul_grid(rows, self.ffn, gate_up, gated)?;
            kernels.prepare_fp16_store(s, &kernels.act_module, "act")?;
            unsafe {
                s.launch_builder(&kernels.swiglu)
                    .arg(&gate_up)
                    .arg(&gated)
                    .arg(&rows_i)
                    .arg(&i32::try_from(self.ffn)?)
                    .arg(&0i32)
                    .launch(cfg)?;
            }
            kernels.finish_fp16_store(s, &kernels.act_module, "ffn")?;
            linear(layer.down, &self.gated, self.ffn, &self.normed, h)?;
            #[cfg(test)]
            if index == 43 && rows > 20 && h > 731 {
                let coordinate = s.clone_dtoh(&self.normed.slice(20 * h + 731..20 * h + 732))?[0];
                println!(
                    "H3_CONDITIONER_MLP layer=43 row=20 column=731 value={coordinate} finite={} utc={}",
                    coordinate.is_finite(),
                    pipeline::composition_stamp()?
                );
            }
            residual(x, normed, rows * h)?;
            if let Some(features) = input.deepstack.get(index) {
                let mut feature = 0usize;
                for &(first, n) in input.runs {
                    residual(
                        x + (2 * first * h) as u64,
                        pointer(features, s) + (2 * feature * h) as u64,
                        n * h,
                    )?;
                    feature += n;
                }
            }
            if let Some(tier) = self.tier.as_mut() {
                tier.ready()?.end(index, s)?;
            }
            if taps.contains(&(index + 1)) {
                tapped.push((index + 1, s.clone_dtoh(&self.x.slice(..rows * h))?));
            }
        }
        fp16_batch.finish(s)?;
        Ok(taps
            .iter()
            .map(|tap| {
                tapped
                    .iter()
                    .find(|(t, _)| t == tap)
                    .map(|(_, v)| v.clone())
                    .unwrap_or_default()
            })
            .collect())
    }
}

/// `[ids.len(), hidden]` BF16 rows of the published embedding table `embed`, read row by row.
pub(crate) fn embedding_rows(
    base: &mut Source<'_>,
    embed: &str,
    hidden: usize,
    ids: &[u32],
    fp16: bool,
) -> Result<Vec<bf16>> {
    let entry = base
        .manifest
        .entries
        .get(embed)
        .with_context(|| format!("manifest lacks {embed}"))?;
    ensure!(
        entry.dtype == Dtype::BF16 && entry.shape.len() == 2 && entry.shape[1] == hidden,
        "{embed}: {:?} {:?}",
        entry.dtype,
        entry.shape
    );
    let row = 2 * hidden;
    let mut out = Vec::with_capacity(ids.len() * hidden);
    let mut flushed = 0u64;
    for &id in ids {
        ensure!((id as usize) < entry.shape[0], "token {id} outside {embed}");
        let bytes = base
            .reader
            .read_range(embed, entry, id as usize * row, row)?;
        ensure!(
            <bf16 as Element>::finite(bytes),
            "{embed}: nonfinite row {id}"
        );
        let mut row_bytes = bytes.to_vec();
        if fp16 {
            flushed += crate::tensors::bf16_weight_to_fp16(embed, &mut row_bytes, false)?;
        }
        out.extend(
            row_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16::from_le_bytes(*b)),
        );
    }
    if flushed > 0 {
        eprintln!("{embed}: BF16 to FP16 flushed {flushed} values to +0");
    }
    Ok(out)
}

/// Fills `out` with `count` standard normals from one documented `(seed, stream)` Philox counter range.
/// `block` selects the launch geometry; the counter-based output is identical for every geometry.
pub(crate) fn draw_normals(
    s: &Arc<CudaStream>,
    normal: &CudaFunction,
    (seed, stream): (u64, u64),
    count: usize,
    block: u32,
) -> Result<CudaSlice<f32>> {
    // The kernel writes every one of the `count` outputs.
    let out = unsafe { s.alloc::<f32>(count) }?;
    let threads = count.div_ceil(4);
    unsafe {
        s.launch_builder(normal)
            .arg(&seed)
            .arg(&stream)
            .arg(&out)
            .arg(&(count as i64))
            .launch(ops::grid(threads.div_ceil(block as usize), block))?;
    }
    Ok(out)
}

/// Runs one MiniMax-H3 i2va request on GPU `device` with the transformer LoRA at `lora` (cuBLAS calibration under
/// `runtime`) and returns its u8 frames and stereo PCM. The four noise draws are generated natively on device from
/// `request.seed`; there is no recorded-draw path. `gguf` replaces the transformer safetensors with one
/// community GGUF file.
pub fn generate(
    model: &Path,
    lora: &Path,
    request: &crate::minimax_h3::H3Request,
    (device, runtime): (usize, &Path),
    gguf: Option<&Path>,
    low_precision_attention: bool,
) -> Result<crate::minimax_h3::H3Output> {
    Ok(pipeline::run(
        model,
        lora,
        request,
        (device, runtime),
        gguf,
        low_precision_attention,
    )?
    .output)
}

pub(crate) fn generate_hyperflow(
    model: &Path,
    transformer: &Path,
    request: &crate::minimax_h3::H3Request,
    device: (usize, &Path),
    low_precision_attention: bool,
) -> Result<crate::minimax_h3::H3Output> {
    Ok(pipeline::run_hyperflow(
        (model, transformer),
        request,
        device,
        low_precision_attention,
    )?
    .output)
}

pub(crate) struct ImageSampleTrace<'a> {
    pub(super) trace: Option<&'a mut Vec<Vec<f32>>>,
    pub(super) entering: Option<&'a [Vec<f32>]>,
}

/// Six published image evaluations. `rows` is `[image rows, 96]`, references first. The returned buffer is those
/// image rows after the six Euler updates. Reference rows stay at their input values. Placement is derived.
pub fn image_sample(
    model: &Path,
    layout: &ImageLayout,
    (device, runtime): (usize, &Path),
    rows: &[f32],
    text: &[bf16],
    low_precision_attention: bool,
) -> Result<Vec<f32>> {
    image_sample_trace(
        model,
        layout,
        (device, runtime),
        rows,
        text,
        ImageSampleTrace {
            trace: None,
            entering: None,
        },
        low_precision_attention,
    )
}

pub(in super::super) fn image_sample_with_device(
    (device, blas, budget): (&Device, &mut Blas, &mut H3Budget),
    model: &Path,
    layout: &ImageLayout,
    (rows, text): (&[f32], &[bf16]),
    (trace, entering): ImageCaptured<'_>,
    low_precision_attention: bool,
) -> Result<Vec<f32>> {
    let image = ImageSpec::read(model)?;
    let spec = image.to_h3_spec();
    let schedule = ImageSchedule::published()?;
    let width = image.row_width();
    ensure!(
        rows.len() == layout.image_indices.len() * width
            && text.len() == layout.text_indices.len() * spec.text_dim
            && !rows.is_empty()
            && rows.iter().all(|v| v.is_finite())
            && text.iter().all(|v| v.to_f32().is_finite()),
        "image sample extents"
    );
    let dir = model.join("transformer_diffusers");
    let manifest = MappedCheckpoint::open_component(&dir, "diffusion_pytorch_model")?
        .minimax_h3_image_manifest(&image)?;
    let plan = image_row_plan(layout, &schedule)?;
    let adaln = AdalnPlan::from_tags(&layout.token_tags, &plan)?;
    let table = AdalnTable::build(device, blas, &dir, &manifest, &spec, &adaln)?;
    budget.charge_device("adaln_table", table.device_bytes())?;
    let mut dit = ImageDit::new(
        (device, blas, budget),
        (&spec, &image),
        layout,
        (&dir, &manifest),
        (
            Placement::Derived,
            crate::prefill::placement_visits(plan.len(), 1)?,
            low_precision_attention,
        ),
    )?;
    let mut kernels = BlockKernels::new(device)?;
    if low_precision_attention {
        bind_low_precision(
            device,
            &mut kernels,
            &mut dit.work,
            &mut dit.text_work,
            &spec,
        )?;
    }
    let s = &device.stream;
    let context = BlockContext {
        s,
        blas,
        kernels: &kernels,
        spec: &spec,
        lora_scale: 1.0,
    };
    dit.sample_host(
        &context,
        (&table, &adaln),
        &schedule,
        (rows, text),
        (trace, entering),
    )
}

/// Same evaluations as [`image_sample`]. `trace` receives the generated rows after each Euler update.
/// `entering`, when present, replaces the image rows before evaluation k.
pub(crate) fn image_sample_trace(
    model: &Path,
    layout: &ImageLayout,
    (device, runtime): (usize, &Path),
    rows: &[f32],
    text: &[bf16],
    ImageSampleTrace { trace, entering }: ImageSampleTrace<'_>,
    low_precision_attention: bool,
) -> Result<Vec<f32>> {
    let device = Device::new(device)?;
    let ops = ops::Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let mut blas = open_blas(
        &device,
        &ops,
        runtime,
        Rc::new(Closure::new(true, "MiniMax-H3-Image".into())),
    )?;
    let mut budget = H3Budget::sample(&device)?;
    image_sample_with_device(
        (&device, &mut blas, &mut budget),
        model,
        layout,
        (rows, text),
        (trace, entering),
        low_precision_attention,
    )
}

/// One Qwen3-VL conditioner prompt: prompt tokens with their image grids and packed `pixel_values`.
pub(crate) struct ConditionerPrompt {
    pub tokens: Vec<u32>,
    pub modality: Vec<u8>,
    pub grids: Vec<crate::vision_input::ImageGrid>,
    pub pixels: Vec<f32>,
}

/// Image-token runs of a prompt as `(first row, rows)`.
pub(crate) fn image_runs(tokens: &[u32], image_token: u32) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (row, &id) in tokens.iter().enumerate() {
        if id != image_token {
            continue;
        }
        match runs.last_mut() {
            Some((first, n)) if *first + *n == row => *n += 1,
            _ => runs.push((row, 1)),
        }
    }
    runs
}

/// BF16 mRoPE table `[rows, head_dim]` of a conditioner cell from its validated position plan.
pub(crate) fn conditioner_rope(
    spec: &crate::model_spec::ModelSpec,
    cell: &ConditionerPrompt,
) -> Result<Vec<bf16>> {
    let vision = spec.vision.as_ref().context("vision missing")?;
    let section = vision.mrope_section.context("mRoPE section missing")?;
    let plan = crate::vision_input::MultimodalInput {
        input_ids: &cell.tokens,
        modality_ids: &cell.modality,
        pixel_values: &cell.pixels,
        grids: &cell.grids,
        audio: &[],
    }
    .validate(spec, cell.tokens.len())?;
    Ok(
        crate::minimax_h3::mrope_table(&plan, section, spec.rope_theta, spec.head_dim)?
            .into_iter()
            .map(bf16::from_f32)
            .collect(),
    )
}

/// Conditioner input of one cell: table rows for text tokens, `merged` for the image rows in order.
pub(crate) fn conditioner_embeds(
    cell: &ConditionerPrompt,
    image_token: u32,
    table: &BTreeMap<u32, Vec<bf16>>,
    merged: &[bf16],
    hidden: usize,
) -> Result<Vec<bf16>> {
    let mut embeds = Vec::with_capacity(cell.tokens.len() * hidden);
    let mut feature = 0usize;
    for &id in &cell.tokens {
        if id == image_token {
            embeds.extend_from_slice(
                merged
                    .get(feature * hidden..(feature + 1) * hidden)
                    .context("fewer image features than image tokens")?,
            );
            feature += 1;
        } else {
            embeds.extend_from_slice(table.get(&id).context("embedding row missing")?);
        }
    }
    ensure!(
        feature * hidden == merged.len(),
        "more image features than image tokens"
    );
    Ok(embeds)
}
