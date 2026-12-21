use super::super::{
    dit_block::{prefetch_mmap_slice, stage_bf16_tensor_from_mmap},
    hlo::{
        DitRefinerBlockHloSpec, emit_bf16_rms_norm, emit_h3_dit_context_embedder,
        emit_h3_dit_refiner_block,
    },
    pjrt::MemoryKindInfo,
};
use super::stack::{prefetch_video_block_mmap, stage_video_block_tensors};
use super::*;
use std::cell::Cell;

fn refiner_head_chunk(rows: usize, heads: usize) -> usize {
    if rows <= 128 {
        heads
    } else if rows <= 512 && heads.is_multiple_of(8) {
        8
    } else if heads.is_multiple_of(4) {
        4
    } else if heads.is_multiple_of(2) {
        2
    } else {
        1
    }
}

enum PlacedRefinerWeights {
    PinnedHost {
        ctx_w: TpuBuffer,
        ctx_b: TpuBuffer,
        blocks: Vec<Vec<TpuBuffer>>,
        final_norm: TpuBuffer,
    },
    DiskStreamed,
}

/// Token refiner (`context_embedder` + 2 refiner blocks with optional online LoRA + `final_norm`),
/// staged in `pinned_host` so the 1.60 GB refiner does not evict HBM-resident DiT blocks.
pub(super) struct TpuVideoTextRefiner {
    spec: H3Spec,
    text_rows: usize,
    lora_rank: usize,
    ctx_exec: TpuExecutable,
    ref_exec: TpuExecutable,
    norm_exec: TpuExecutable,
    weights: PlacedRefinerWeights,
    logged_runtime_unaligned: Cell<bool>,
}

impl TpuVideoTextRefiner {
    pub(super) fn load(
        dev: &TpuDevice,
        spec: &H3Spec,
        (base_ckpt, lora_ckpt): (&MappedCheckpoint, Option<&MappedCheckpoint>),
        (text_rows, lora_rank): (usize, usize),
        pinned_target: Option<&MemoryKindInfo>,
        unaligned: &mut Vec<String>,
    ) -> Result<Self> {
        let ctx_exec = dev.compile_mlir(&emit_h3_dit_context_embedder(
            text_rows,
            spec.text_dim,
            spec.hidden,
        )?)?;
        let ref_exec = dev.compile_mlir(&emit_h3_dit_refiner_block(&DitRefinerBlockHloSpec {
            rows: text_rows,
            hidden: spec.hidden,
            heads: spec.heads,
            head_dim: spec.head_dim,
            ffn: spec.ffn,
            head_chunk: refiner_head_chunk(text_rows, spec.heads),
            lora_rank,
            norm_eps: spec.norm_eps,
            qk_norm_eps: spec.qk_norm_eps,
        })?)?;
        let norm_exec = dev.compile_mlir(&emit_bf16_rms_norm(
            text_rows,
            spec.hidden,
            spec.final_norm_eps,
        )?)?;

        let weights = if let Some(pinned) = pinned_target {
            if let Ok(v) = base_ckpt.tensor("context_embedder.weight") {
                prefetch_mmap_slice(v.data());
            }
            for layer in 0..spec.refiner_layers {
                prefetch_video_block_mmap(
                    base_ckpt,
                    lora_ckpt,
                    spec,
                    lora_rank,
                    &format!("token_refiner.refiner_blocks.{layer}"),
                );
            }
            let ctx_w = stage_bf16_tensor_from_mmap(
                dev,
                base_ckpt,
                "context_embedder.weight",
                &[spec.hidden, spec.text_dim],
                Some(pinned),
                unaligned,
            )?;
            let ctx_b = stage_bf16_tensor_from_mmap(
                dev,
                base_ckpt,
                "context_embedder.bias",
                &[spec.hidden],
                Some(pinned),
                unaligned,
            )?;
            let mut blocks = Vec::with_capacity(spec.refiner_layers);
            for layer in 0..spec.refiner_layers {
                blocks.push(stage_video_block_tensors(
                    dev,
                    base_ckpt,
                    lora_ckpt,
                    (
                        spec,
                        lora_rank,
                        &format!("token_refiner.refiner_blocks.{layer}"),
                    ),
                    Some(pinned),
                    unaligned,
                )?);
            }
            let final_norm = stage_bf16_tensor_from_mmap(
                dev,
                base_ckpt,
                "token_refiner.final_norm.weight",
                &[spec.hidden],
                Some(pinned),
                unaligned,
            )?;
            ctx_w
                .await_ready()
                .context("await context_embedder.weight")?;
            ctx_b.await_ready().context("await context_embedder.bias")?;
            for (layer, bufs) in blocks.iter().enumerate() {
                for b in bufs {
                    b.await_ready()
                        .with_context(|| format!("await refiner block {layer}"))?;
                }
            }
            final_norm
                .await_ready()
                .context("await token_refiner.final_norm.weight")?;
            PlacedRefinerWeights::PinnedHost {
                ctx_w,
                ctx_b,
                blocks,
                final_norm,
            }
        } else {
            PlacedRefinerWeights::DiskStreamed
        };

        Ok(Self {
            spec: spec.clone(),
            text_rows,
            lora_rank,
            ctx_exec,
            ref_exec,
            norm_exec,
            weights,
            logged_runtime_unaligned: Cell::new(false),
        })
    }

    pub(super) fn run(
        &self,
        dev: &TpuDevice,
        (base_ckpt, lora_ckpt): (&MappedCheckpoint, Option<&MappedCheckpoint>),
        raw_text: &[bf16],
        lora_scale_hbm: Option<&TpuBuffer>,
        #[cfg(test)] skip_refiner_blocks: bool,
    ) -> Result<TpuBuffer> {
        ensure!(
            raw_text.len() == self.text_rows * self.spec.text_dim,
            "raw text len {} != {} * {}",
            raw_text.len(),
            self.text_rows,
            self.spec.text_dim
        );
        let sem = HostSemantics::ImmutableOnlyDuringCall;
        let text_in = dev.upload_bf16(
            raw_text,
            &[self.text_rows as i64, self.spec.text_dim as i64],
            sem,
        )?;
        let out_bytes = self.text_rows * self.spec.hidden * 2;
        let mut runtime_unaligned = Vec::new();

        let (cw, cb) = match &self.weights {
            PlacedRefinerWeights::PinnedHost { ctx_w, ctx_b, .. } => (
                dev.copy_buffer_to_default_hbm_async(ctx_w)?,
                dev.copy_buffer_to_default_hbm_async(ctx_b)?,
            ),
            PlacedRefinerWeights::DiskStreamed => (
                stage_bf16_tensor_from_mmap(
                    dev,
                    base_ckpt,
                    "context_embedder.weight",
                    &[self.spec.hidden, self.spec.text_dim],
                    None,
                    &mut runtime_unaligned,
                )?,
                stage_bf16_tensor_from_mmap(
                    dev,
                    base_ckpt,
                    "context_embedder.bias",
                    &[self.spec.hidden],
                    None,
                    &mut runtime_unaligned,
                )?,
            ),
        };
        cw.await_ready()?;
        cb.await_ready()?;
        let mut x = self
            .ctx_exec
            .execute(&[&text_in, &cw, &cb], &[out_bytes])?
            .pop()
            .context("context_embedder returned zero outputs")?;
        drop((text_in, cw, cb));

        #[cfg(not(test))]
        let run_refiner_blocks = true;
        #[cfg(test)]
        let run_refiner_blocks = !skip_refiner_blocks;
        if run_refiner_blocks {
            for layer in 0..self.spec.refiner_layers {
                let block_bufs: Vec<TpuBuffer> = match &self.weights {
                    PlacedRefinerWeights::PinnedHost { blocks, .. } => blocks[layer]
                        .iter()
                        .map(|b| dev.copy_buffer_to_default_hbm_async(b))
                        .collect::<Result<Vec<_>>>()?,
                    PlacedRefinerWeights::DiskStreamed => stage_video_block_tensors(
                        dev,
                        base_ckpt,
                        lora_ckpt,
                        (
                            &self.spec,
                            self.lora_rank,
                            &format!("token_refiner.refiner_blocks.{layer}"),
                        ),
                        None,
                        &mut runtime_unaligned,
                    )?,
                };
                for b in &block_bufs {
                    b.await_ready()?;
                }
                let mut args: Vec<&TpuBuffer> =
                    Vec::with_capacity(1 + block_bufs.len() + usize::from(self.lora_rank > 0));
                args.push(&x);
                for b in &block_bufs[..10] {
                    args.push(b);
                }
                if self.lora_rank > 0 {
                    let scale =
                        lora_scale_hbm.context("refiner lora_rank > 0 requires lora_scale_hbm")?;
                    args.push(scale);
                    for b in &block_bufs[10..] {
                        args.push(b);
                    }
                }
                x = self
                    .ref_exec
                    .execute(&args, &[out_bytes])?
                    .pop()
                    .with_context(|| format!("refiner block {layer} returned zero outputs"))?;
                drop(block_bufs);
            }
        }

        let fn_w = match &self.weights {
            PlacedRefinerWeights::PinnedHost { final_norm, .. } => {
                dev.copy_buffer_to_default_hbm_async(final_norm)?
            }
            PlacedRefinerWeights::DiskStreamed => stage_bf16_tensor_from_mmap(
                dev,
                base_ckpt,
                "token_refiner.final_norm.weight",
                &[self.spec.hidden],
                None,
                &mut runtime_unaligned,
            )?,
        };
        fn_w.await_ready()?;
        let out = self
            .norm_exec
            .execute(&[&x, &fn_w], &[out_bytes])?
            .pop()
            .context("token_refiner.final_norm returned zero outputs")?;
        drop((x, fn_w));
        if !self.logged_runtime_unaligned.get() && !runtime_unaligned.is_empty() {
            log_unaligned_scratch_once(&runtime_unaligned);
            self.logged_runtime_unaligned.set(true);
        }
        Ok(out)
    }

    pub(super) fn is_disk_streamed(&self) -> bool {
        matches!(self.weights, PlacedRefinerWeights::DiskStreamed)
    }
}
