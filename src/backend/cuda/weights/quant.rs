use crate::backend::cuda::ops::common::{Fp16Fault, fp16_fault, run_fp16_fault};
use crate::backend::gpu::CudaContext;
use crate::backend::gpu::CudaFunction;
use crate::backend::gpu::CudaStream;
use crate::backend::gpu::PushKernelArg;
use crate::format::checkpoint::TensorEntry;
use crate::format::gguf::GgmlType;
use anyhow::{Context, Result, bail, ensure};
use safetensors::Dtype;
use std::sync::Arc;

/// The GGUF dequant kernels, loaded once from the `q4_0_linear` cubin.
pub(crate) struct QuantKernels {
    dequant_bf16: CudaFunction,
    dequant_f32: CudaFunction,
    swap_halves: CudaFunction,
    f16_to_bf16: CudaFunction,
    fp16_fault: Fp16Fault,
}

/// One dequant launch: the source bytes, the destination buffer and its element type.
pub(crate) struct DequantCopy {
    pub source: u64,
    pub destination: u64,
    pub elements: usize,
    pub dtype: Dtype,
}

impl QuantKernels {
    pub(crate) fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = crate::backend::cuda::cubin::module(ctx, "q4_0_linear")?;
        let fp16_fault = fp16_fault(ctx, &module, "GGUF dequant")?;
        Ok(Self {
            dequant_bf16: module.load_function("q4_0_dequant_bf16")?,
            dequant_f32: module.load_function("q4_0_dequant_f32")?,
            swap_halves: module.load_function("q4_0_dequant_swap_halves_bf16")?,
            f16_to_bf16: module.load_function("f16_to_bf16")?,
            fp16_fault,
        })
    }

    /// Dequantizes `entry`'s `copy.source` bytes into `copy.destination` (`copy.elements` of `copy.dtype`).
    pub(crate) fn dequant(
        &self,
        s: &Arc<CudaStream>,
        name: &str,
        entry: &TensorEntry,
        copy: DequantCopy,
    ) -> Result<()> {
        let DequantCopy {
            source,
            destination,
            elements,
            dtype,
        } = copy;
        match entry.quant.context("quantized entry")? {
            GgmlType::F16 => {
                ensure!(
                    dtype == Dtype::BF16 && elements.checked_mul(2) == Some(entry.bytes),
                    "{name}: F16 GGUF source cannot fill a {dtype:?} buffer"
                );
                let n = elements as u64;
                run_fp16_fault(&self.fp16_fault, s, || unsafe {
                    s.launch_builder(&self.f16_to_bf16)
                        .arg(&source)
                        .arg(&destination)
                        .arg(&(n as i64))
                        .launch(crate::backend::cuda::ops::common::flat(n as usize))?;
                    Ok(())
                })?;
            }
            GgmlType::Q4_0 => {
                let blocks = entry.bytes / 18;
                ensure!(
                    entry.bytes.is_multiple_of(18) && blocks.checked_mul(32) == Some(elements),
                    "{name}: {} source bytes do not fill a {elements}-element buffer",
                    entry.bytes
                );
                if entry.swap_halves {
                    ensure!(
                        dtype == Dtype::BF16 && entry.shape.len() == 2,
                        "{name}: swap_halves needs a 2-D BF16 tensor"
                    );
                    let (rows, cols) = (entry.shape[0] as u64, entry.shape[1] as u64);
                    ensure!(
                        rows > 0
                            && rows.is_multiple_of(2)
                            && cols > 0
                            && cols.is_multiple_of(32)
                            && entry.shape[0].checked_mul(entry.shape[1]) == Some(elements),
                        "{name}: invalid Q4_0 swap dimensions"
                    );
                    run_fp16_fault(&self.fp16_fault, s, || unsafe {
                        s.launch_builder(&self.swap_halves)
                            .arg(&source)
                            .arg(&destination)
                            .arg(&(rows as i64))
                            .arg(&(cols as i64))
                            .launch(crate::backend::cuda::ops::common::flat(
                                (rows as usize) * (cols as usize) / 32,
                            ))?;
                        Ok(())
                    })?;
                } else if dtype == Dtype::BF16 {
                    run_fp16_fault(&self.fp16_fault, s, || unsafe {
                        s.launch_builder(&self.dequant_bf16)
                            .arg(&source)
                            .arg(&destination)
                            .arg(&(blocks as i64))
                            .launch(crate::backend::cuda::ops::common::flat(blocks))?;
                        Ok(())
                    })?;
                } else if dtype == Dtype::F32 {
                    unsafe {
                        s.launch_builder(&self.dequant_f32)
                            .arg(&source)
                            .arg(&destination)
                            .arg(&(blocks as i64))
                            .launch(crate::backend::cuda::ops::common::flat(blocks))?;
                    }
                } else {
                    bail!("{name}: Q4_0 source cannot fill a {dtype:?} buffer");
                }
            }
            other => bail!("{name}: unsupported GGUF type {other:?}"),
        }
        Ok(())
    }
}

/// Whether a stored GGUF type dequantizes into its device slot; the other accepted types pass through.
pub(crate) fn dequantizes(quant: Option<GgmlType>, fp16: bool) -> bool {
    matches!(quant, Some(GgmlType::Q4_0)) || (!fp16 && quant == Some(GgmlType::F16))
}

/// Device slot bytes of a streamed linear: the BF16 tile for a dequantized entry, the stored bytes otherwise.
pub(crate) fn device_slot_bytes(name: &str, entry: &TensorEntry) -> Result<usize> {
    match entry.quant {
        Some(GgmlType::F16 | GgmlType::Q4_0) => {
            ensure!(entry.shape.len() == 2, "{name}: quantized entry is not 2-D");
            let elements = entry.shape[0]
                .checked_mul(entry.shape[1])
                .context("GGUF element count")?;
            let width = match (entry.quant, entry.dtype) {
                (Some(GgmlType::F16), Dtype::BF16) => {
                    ensure!(
                        elements.checked_mul(2) == Some(entry.bytes),
                        "{name}: invalid F16 source extent"
                    );
                    2
                }
                (Some(GgmlType::Q4_0), Dtype::BF16 | Dtype::F32) => {
                    ensure!(
                        entry.bytes.is_multiple_of(18)
                            && elements.is_multiple_of(32)
                            && entry.bytes / 18 == elements / 32,
                        "{name}: invalid Q4_0 source extent"
                    );
                    if entry.dtype == Dtype::F32 { 4 } else { 2 }
                }
                _ => bail!("{name}: unsupported GGUF slot dtype {:?}", entry.dtype),
            };
            elements
                .checked_mul(width)
                .with_context(|| format!("{name}: GGUF slot size overflow"))
        }
        Some(GgmlType::F32 | GgmlType::Bf16) => Ok(entry.bytes),
        Some(other) => bail!("{name}: quantized entry type {other:?} has no device path"),
        None => Ok(entry.bytes),
    }
}

/// The immutable source is finite and Q4_0 products fit the physical destination.
pub(crate) fn quant_source_finite(
    name: &str,
    entry: &TensorEntry,
    bytes: &[u8],
    fp16: bool,
) -> Result<()> {
    ensure!(
        entry.bytes == bytes.len(),
        "{name}: incomplete stored tensor"
    );
    match entry.quant {
        None | Some(GgmlType::F32) if entry.dtype == Dtype::F32 => {
            let (words, rest) = bytes.as_chunks::<4>();
            ensure!(
                rest.is_empty() && words.iter().all(|v| f32::from_le_bytes(*v).is_finite()),
                "{name}: nonfinite or partial F32 source"
            );
        }

        Some(GgmlType::F16) => {
            let (words, rest) = bytes.as_chunks::<2>();
            ensure!(
                rest.is_empty(),
                "{name}: F16 source is not a whole number of values"
            );
            ensure!(
                words
                    .iter()
                    .all(|v| half::f16::from_bits(u16::from_le_bytes(*v)).is_finite()),
                "{name}: nonfinite F16 value"
            );
        }
        Some(GgmlType::Q4_0) => {
            let (blocks, rest) = bytes.as_chunks::<18>();
            ensure!(
                rest.is_empty(),
                "{name}: Q4_0 source is not a whole number of blocks"
            );
            if !fp16 || entry.dtype == Dtype::F32 {
                if let Some(i) = blocks
                    .iter()
                    .position(|b| (u16::from_le_bytes([b[0], b[1]]) & 0x7c00) == 0x7c00)
                {
                    bail!("{name}: nonfinite Q4_0 scale in block {i}");
                }
                return Ok(());
            }
            for (i, block) in blocks.iter().enumerate() {
                let bits = u16::from_le_bytes([block[0], block[1]]);
                if bits & 0x7fff > half::f16::from_f32_const(8188.0).to_bits() {
                    let scale = half::f16::from_bits(bits).to_f32();
                    ensure!(
                        scale.is_finite(),
                        "{name}: nonfinite Q4_0 scale in block {i}"
                    );
                    for (j, &packed) in block[2..].iter().enumerate() {
                        for (lane, code) in [(j, packed & 15), (j + 16, packed >> 4)] {
                            let value = scale * (i32::from(code) - 8) as f32;
                            ensure!(
                                half::f16::from_f32(value).is_finite(),
                                "{name}: Q4_0 block {i} lane {lane} exceeds FP16 range"
                            );
                        }
                    }
                }
            }
        }
        _ => {}
    }
    Ok(())
}
