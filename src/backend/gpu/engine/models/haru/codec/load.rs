use super::{BIAS_MODE, BlockWeights, Buffers, Rows, Stack, Weights, upload, vector};
use crate::backend::gpu::ops::blas::Blas;
use crate::models::haru::{CodecModule, CodecModuleKind};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaStream;
use half::bf16;
use std::path::Path;
use std::sync::Arc;

impl Stack {
    /// The modules of one stack with their weights and their slots for calls that leave `rows`
    /// rows after each module, in the modules' order; the GEMM plans are bound for those counts.
    pub(super) fn load(
        dir: &Path,
        stream: &Arc<CudaStream>,
        blas: &mut Blas,
        modules: Vec<CodecModule>,
        rows: &[usize],
    ) -> Result<Self> {
        ensure!(
            rows.len() == modules.len() && rows.iter().all(|&rows| rows > 0),
            "a codec stack's row counts are one positive count a module"
        );
        ensure!(
            matches!(
                modules.first().map(|module| module.kind),
                Some(CodecModuleKind::Conv)
            ),
            "the first module of a codec stack is a convolution"
        );
        let tensors: Vec<Vec<(String, Vec<usize>)>> =
            modules.iter().map(CodecModule::tensors).collect();
        let names: Vec<(String, Vec<usize>)> = tensors.iter().flatten().cloned().collect();
        let mut uploaded = upload(dir, stream, &names)?.into_iter();
        let mut weights = Vec::new();
        let mut buffers = Vec::new();
        let mut slots = Vec::new();
        let mut metas = Vec::new();
        for (index, (module, tensors)) in modules.iter().zip(&tensors).enumerate() {
            let mut own = uploaded.by_ref().take(tensors.len());
            let mut next = || own.next().context("codec tensor missing after the upload");
            let rows = rows[index];
            let (input, output) = (
                usize::try_from(module.channels.0)?,
                usize::try_from(module.channels.1)?,
            );
            let (kernel, stride, context) = (
                usize::try_from(module.kernel)?,
                usize::try_from(module.stride)?,
                usize::try_from(module.context)?,
            );
            let mut slot = |values: usize| -> Result<usize> {
                slots.push(stream.alloc_zeros::<bf16>(values)?);
                Ok(slots.len() - 1)
            };
            metas.push(None);
            match module.kind {
                CodecModuleKind::Conv => {
                    let weight = next()?;
                    let bias = next()?;
                    blas.prepare_biased(
                        u32::try_from(rows)?,
                        u32::try_from(output)?,
                        u32::try_from(input * kernel)?,
                        vector(&bias, stream, output)?,
                        BIAS_MODE,
                    )?;
                    buffers.push(Buffers::Conv {
                        input: slot((context + rows * stride) * input)?,
                        state: slot(context * input)?,
                        columns: slot(rows * input * kernel)?,
                        out: slot(rows * output)?,
                    });
                    weights.push(Weights::Conv { weight, bias });
                }
                CodecModuleKind::Transpose => {
                    let weight = next()?;
                    let bias = next()?;
                    buffers.push(Buffers::Transpose {
                        out: slot(rows * output)?,
                        state: slot(stride * output)?,
                    });
                    weights.push(Weights::Transpose { weight, bias });
                }
                CodecModuleKind::Block => {
                    let norm = next()?;
                    let conv_weight = next()?;
                    let conv_bias = next()?;
                    let gamma = next()?;
                    let ffn_norm = next()?;
                    let fc1_weight = next()?;
                    let fc1_bias = next()?;
                    let fc2_weight = next()?;
                    let fc2_bias = next()?;
                    let ffn_gamma = next()?;
                    let wide = 4 * output;
                    blas.prepare_biased(
                        u32::try_from(rows)?,
                        u32::try_from(wide)?,
                        u32::try_from(output)?,
                        vector(&fc1_bias, stream, wide)?,
                        BIAS_MODE,
                    )?;
                    blas.prepare_biased(
                        u32::try_from(rows)?,
                        u32::try_from(output)?,
                        u32::try_from(wide)?,
                        vector(&fc2_bias, stream, output)?,
                        BIAS_MODE,
                    )?;
                    let meta = crate::plan::op_contract::SequenceMeta {
                        prefix: 0,
                        valid_rows: i32::try_from(rows)?,
                        key_count: i32::try_from(rows)?,
                        capacity: i32::try_from(rows)?,
                        causal: 1,
                        reserved: [0; 3],
                    };
                    *metas.last_mut().context("no module")? = Some(stream.clone_htod(&[
                        meta.prefix,
                        meta.valid_rows,
                        meta.key_count,
                        meta.capacity,
                        meta.causal,
                        0,
                        0,
                        0,
                    ])?);
                    buffers.push(Buffers::Block {
                        conv_input: slot((context + rows) * output)?,
                        state: slot(context * output)?,
                        mixed: slot(rows * output)?,
                        ffn_normed: slot(rows * output)?,
                        wide: slot(rows * wide)?,
                        ffn: slot(rows * output)?,
                    });
                    weights.push(Weights::Block(Box::new(BlockWeights {
                        norm,
                        conv_weight,
                        conv_bias,
                        gamma,
                        ffn_norm,
                        fc1_weight,
                        fc1_bias,
                        fc2_weight,
                        fc2_bias,
                        ffn_gamma,
                    })));
                }
            }
        }
        ensure!(
            uploaded.next().is_none(),
            "codec tensors are left after the modules"
        );
        // A convolution's or a transposed convolution's rows go to the next convolution's input,
        // after its state, when no transposed convolution stands between: a block passes its rows
        // on in place. Otherwise they go to the module's own output slot.
        let writes = modules
            .iter()
            .enumerate()
            .map(|(index, module)| -> Result<Option<Rows>> {
                let own = match &buffers[index] {
                    Buffers::Block { .. } => return Ok(None),
                    Buffers::Conv { out, .. } | Buffers::Transpose { out, .. } => *out,
                };
                let rows = rows[index];
                let output = usize::try_from(module.channels.1)?;
                let later = (index + 1..modules.len())
                    .find(|&later| modules[later].kind != CodecModuleKind::Block);
                let target = match later {
                    Some(later) if modules[later].kind == CodecModuleKind::Conv => {
                        let Buffers::Conv { input, .. } = &buffers[later] else {
                            unreachable!("a convolution holds a convolution's slots")
                        };
                        Rows {
                            buffer: *input,
                            first: usize::try_from(modules[later].context)?
                                * usize::try_from(modules[later].channels.0)?,
                            rows,
                            channels: output,
                        }
                    }
                    _ => Rows {
                        buffer: own,
                        first: 0,
                        rows,
                        channels: output,
                    },
                };
                Ok(Some(target))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            modules,
            weights,
            buffers,
            slots,
            metas,
            writes,
            rows: rows.to_vec(),
            traced: false,
            outputs: Vec::new(),
        })
    }
}
