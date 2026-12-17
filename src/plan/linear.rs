//! Checked single-layer materialization layout, shared by planner and Linear.
use crate::format::checkpoint::TensorManifest;
use crate::model_spec::LinearFormat;
use anyhow::{Context, Result, ensure};
use safetensors::Dtype;
use std::collections::BTreeMap;

/// Activation tile width of gemm_skinny_bf16.
pub const MAX_SKINNY_ROWS: usize = 16;

#[cfg(any(feature = "cuda", test))]
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub(crate) struct NvFp4MMaxPlan {
    pub sm: u32,
    pub sms: usize,
    pub clock_khz: i32,
    pub memory_bytes_per_second: f64,
    pub tc_flops_per_sm_clock: u32,
    pub peak_tc_flops_per_second: f64,
    pub ridge_flops_per_byte: f64,
    pub m_max: usize,
}

#[cfg(any(feature = "cuda", test))]
impl NvFp4MMaxPlan {
    pub(crate) fn derive(device: &crate::backend::setup::DeviceInfo) -> Result<Self> {
        use crate::backend::setup::DeviceArchitecture;
        let DeviceArchitecture::Cuda(sm @ (75 | 80 | 86 | 87 | 89 | 90 | 100 | 120 | 121)) =
            device.arch
        else {
            anyhow::bail!("unsupported NVFP4 projection architecture {}", device.arch);
        };
        let sms = device.sms;
        let clock_khz = device.clock_khz;
        let memory_bytes_per_second = device.memory_bytes_per_second;
        ensure!(
            memory_bytes_per_second.is_finite() && memory_bytes_per_second > 0.0,
            "invalid device bandwidth for NVFP4 m_max: {memory_bytes_per_second}"
        );
        let sm_clocks_per_second = sms as f64 * f64::from(clock_khz) * 1000.0;
        let device_peak = device.peak_tensor_ops_per_second(false)?;
        let peak_tc_flops_per_second = if sm == 90 {
            // Hopper NVFP4 prefill uses warp-level MMA at 2,048 FLOPs per SM clock.
            device_peak.min(2048.0 * sm_clocks_per_second)
        } else {
            device_peak
        };
        let rate = (peak_tc_flops_per_second / sm_clocks_per_second).round() as u32;
        let ridge_flops_per_byte = peak_tc_flops_per_second / memory_bytes_per_second;
        ensure!(
            ridge_flops_per_byte.is_finite() && ridge_flops_per_byte < 4096.0 / 7.0,
            "NVFP4 ridge_flops_per_byte={ridge_flops_per_byte} exceeds asymptotic byte-savings bound"
        );
        // GB10 BM128 group medians reached 13.5% of BF16 peak at 2,048 rows.
        let fused_ridge = if sm == 121 {
            ridge_flops_per_byte * 0.25
        } else {
            ridge_flops_per_byte
        };
        let mut m = MAX_SKINNY_ROWS + 1;
        loop {
            let bm_fused = if m <= 64 { 64usize } else { 128usize };
            let lt_passes = m.div_ceil(256) as f64;
            let fused_passes = m.div_ceil(bm_fused) as f64;
            let delta_bytes_per_weight = 2.5625 + 2.0 * lt_passes - 0.5625 * fused_passes;
            if delta_bytes_per_weight <= 0.0
                || (2.0 * m as f64) / delta_bytes_per_weight > fused_ridge
            {
                break;
            }
            m = m.checked_add(1).context("NVFP4 m_max overflow")?;
        }
        if sm == 121 {
            m = m.next_multiple_of(128);
        }
        Ok(Self {
            sm,
            sms,
            clock_khz,
            memory_bytes_per_second,
            tc_flops_per_sm_clock: rate,
            peak_tc_flops_per_second,
            ridge_flops_per_byte,
            m_max: m,
        })
    }
}

/// The row counts a per-channel FP8 weight serves on its codes: a fused MMA kernel decodes each
/// weight in registers in place of a materialization followed by Lt over the materialized BF16.
#[cfg(any(feature = "cuda", test))]
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub(crate) struct Fp8ChannelMMaxPlan {
    pub sm: u32,
    pub sms: usize,
    pub clock_khz: i32,
    pub memory_bytes_per_second: f64,
    pub tc_flops_per_sm_clock: u32,
    pub peak_tc_flops_per_second: f64,
    pub ridge_flops_per_byte: f64,
    pub efficiency: f64,
    pub m_max: usize,
}

#[cfg(any(feature = "cuda", test))]
impl Fp8ChannelMMaxPlan {
    /// The share of the device's Tensor Core rate the fused kernel is credited with.
    pub(crate) const EFFICIENCY: f64 = 0.5;

    /// `m_max` is the first row count whose fused pass costs more than the bytes it saves: rows
    /// rise from `MAX_SKINNY_ROWS + 1`, the first row above the per-channel skinny kernels, while
    /// `2 * m` FLOP a weight at `EFFICIENCY` of the peak rate cost less than the
    /// `3 + 2 * Lt passes - fused passes` bytes a weight does not move. The rate is the detected
    /// dense BF16 rate of the device `name` at F32 accumulation; on sm_90 the warp-level
    /// `mma.sync` runs at 2,048 FLOPs an SM clock.
    pub(crate) fn derive(
        sm: u32,
        name: &str,
        sms: usize,
        clock_khz: i32,
        memory_bytes_per_second: f64,
    ) -> Result<Self> {
        let detected = crate::backend::setup::cuda_dense_fp32_accumulate_ops(sm, name)?;
        ensure!(
            sms > 0
                && clock_khz > 0
                && memory_bytes_per_second.is_finite()
                && memory_bytes_per_second >= 1.0e9,
            "invalid device topology for FP8 channel m_max: sms={sms} clock_khz={clock_khz} bw={memory_bytes_per_second}"
        );
        let rate = if sm == 90 {
            detected.min(2048)
        } else {
            detected
        };
        let peak_tc_flops_per_second =
            f64::from(rate) * (sms as f64) * (f64::from(clock_khz) * 1000.0);
        let ridge_flops_per_byte = peak_tc_flops_per_second / memory_bytes_per_second;
        let mut m = MAX_SKINNY_ROWS + 1;
        loop {
            let bm_fused = if m <= 64 { 64usize } else { 128usize };
            let saved_bytes_per_weight =
                3.0 + 2.0 * m.div_ceil(256) as f64 - m.div_ceil(bm_fused) as f64;
            if saved_bytes_per_weight <= 0.0
                || (2.0 * m as f64) / saved_bytes_per_weight
                    > ridge_flops_per_byte * Self::EFFICIENCY
            {
                break;
            }
            m = m.checked_add(1).context("FP8 channel m_max overflow")?;
        }
        Ok(Self {
            sm,
            sms,
            clock_khz,
            memory_bytes_per_second,
            tc_flops_per_sm_clock: rate,
            peak_tc_flops_per_second,
            ridge_flops_per_byte,
            efficiency: Self::EFFICIENCY,
            m_max: m,
        })
    }

    /// The last row count that takes the fused pass.
    pub(crate) fn direct_rows(&self) -> usize {
        self.m_max - 1
    }
}

#[derive(Debug)]
pub struct DequantSlot {
    pub offset_bytes: u64,
    pub n: u32,
    pub k: u32,
    pub scale_name: String,
}
#[derive(Debug)]
pub struct LayerDequantPlan {
    pub layer: u32,
    pub prefix: String,
    pub bytes: u64,
    pub slots: BTreeMap<String, DequantSlot>,
}
impl LayerDequantPlan {
    pub fn from_model(
        manifest: &TensorManifest,
        layer: u32,
        spec: &crate::model_spec::ModelSpec,
    ) -> Result<Self> {
        let plan = Self::from_manifest(manifest, layer, spec.linear_format)?;
        if layer == 45 && spec.architecture == crate::model_spec::Architecture::Glm5Next {
            return Ok(plan);
        }
        let layout = spec
            .layers
            .get(layer as usize)
            .context("linear layer outside model specification")?;
        if spec.architecture == crate::model_spec::Architecture::Glm5Next
            && layout.mixer == crate::model_spec::Mixer::FullAttention
        {
            manifest.validate_dsa_layer(spec, layer, &plan.prefix)?;
        }
        Ok(plan)
    }

    pub fn from_manifest(
        manifest: &TensorManifest,
        layer: u32,
        format: LinearFormat,
    ) -> Result<Self> {
        let language = format!("model.language_model.layers.{layer}.");
        let model = format!("model.layers.{layer}.");
        let direct = format!("language_model.layers.{layer}.");
        let haru = format!("lm.layers.{layer}.");
        let count = |prefix: &str| {
            manifest
                .entries
                .keys()
                .filter(|name| name.starts_with(prefix))
                .count()
        };
        let language_count = count(&language);
        let model_count = count(&model);
        let direct_count = count(&direct);
        let haru_count = count(&haru);
        ensure!(
            language_count > 0 || model_count > 0 || direct_count > 0 || haru_count > 0,
            "missing linear layer {layer}"
        );
        ensure!(
            [language_count, model_count, direct_count, haru_count]
                .into_iter()
                .filter(|&count| count > 0)
                .count()
                == 1,
            "layer {layer} has ambiguous tensor namespaces"
        );
        let prefix = if language_count > 0 {
            language
        } else if model_count > 0 {
            model
        } else if direct_count > 0 {
            direct
        } else {
            haru
        };
        Self::build(manifest, layer, prefix, format)
    }

    pub fn mtp(manifest: &TensorManifest) -> Result<Self> {
        Self::build(
            manifest,
            0,
            "mtp.layers.0.".into(),
            LinearFormat::fp8_block([128, 128], Dtype::BF16)?,
        )
    }

    fn build(
        manifest: &TensorManifest,
        layer: u32,
        prefix: String,
        format: LinearFormat,
    ) -> Result<Self> {
        let mut bytes = 0u64;
        let mut slots = BTreeMap::new();
        let mut native = 0usize;
        let mut push_slot = |name: String, n: u32, k: u32, scale_name: String| -> Result<()> {
            let size = u64::from(n)
                .checked_mul(u64::from(k))
                .and_then(|v| v.checked_mul(2))
                .context("dequant size overflow")?;
            let offset_bytes = bytes
                .checked_add(255)
                .context("dequant alignment overflow")?
                & !255;
            bytes = offset_bytes
                .checked_add(size)
                .context("layer arena overflow")?;
            slots.insert(
                name,
                DequantSlot {
                    offset_bytes,
                    n,
                    k,
                    scale_name,
                },
            );
            Ok(())
        };
        if format == LinearFormat::NvFp4 {
            for (name, e) in &manifest.entries {
                if !e.load || e.is_routed_expert() || !name.starts_with(&prefix) {
                    continue;
                }
                ensure!(
                    !(e.dtype == Dtype::F8_E4M3 && name.ends_with(".weight")),
                    "FP8 weight in NVFP4 layer: {name}"
                );
                if e.dtype != Dtype::U8 {
                    continue;
                }
                ensure!(e.shape.len() == 2, "linear weight is not a matrix");
                let n = u32::try_from(e.shape[0])?;
                let packed_k = u32::try_from(e.shape[1])?;
                let k = packed_k.checked_mul(2).context("NVFP4 K extent overflow")?;
                ensure!(
                    n > 0
                        && k > 0
                        && k.is_multiple_of(16)
                        && Some(e.bytes) == e.shape[0].checked_mul(e.shape[1]),
                    "invalid NVFP4 weight layout: {name}"
                );
                let stem = name.strip_suffix(".weight").context("NVFP4 weight name")?;
                let scale_name = format!("{stem}.weight_scale");
                ensure!(
                    e.scale_name.as_ref() == Some(&scale_name),
                    "NVFP4 scale name mismatch"
                );
                let scale = manifest
                    .entries
                    .get(&scale_name)
                    .context("NVFP4 weight missing scale")?;
                let groups = (k / 16) as usize;
                ensure!(
                    scale.load
                        && scale.dtype == Dtype::F8_E4M3
                        && scale.shape == [n as usize, groups]
                        && Some(scale.bytes) == (n as usize).checked_mul(groups),
                    "NVFP4 scale layout mismatch: {scale_name}"
                );
                for aux in ["weight_scale_2", "input_scale"] {
                    let scalar = manifest
                        .entries
                        .get(&format!("{stem}.{aux}"))
                        .with_context(|| format!("NVFP4 weight missing {aux}"))?;
                    ensure!(
                        scalar.load
                            && scalar.dtype == Dtype::F32
                            && scalar.shape.is_empty()
                            && scalar.bytes == 4,
                        "NVFP4 {aux} layout mismatch: {stem}.{aux}"
                    );
                }
                push_slot(name.clone(), n, k, scale_name)?;
            }
        } else {
            for (name, e) in &manifest.entries {
                if !e.load || e.is_routed_expert() || !name.starts_with(&prefix) {
                    continue;
                }
                ensure!(
                    !(e.dtype == Dtype::U8 && e.is_linear_projection()),
                    "NVFP4 weight in {format:?} layer: {name}"
                );
                if e.dtype != Dtype::F8_E4M3 {
                    continue;
                }
                ensure!(e.shape.len() == 2, "linear weight is not a matrix");
                let n = u32::try_from(e.shape[0])?;
                let k = u32::try_from(e.shape[1])?;
                let layout = format.fp8_layout().context("FP8 scale layout missing")?;
                let scale_name = format!(
                    "{}.{}",
                    name.strip_suffix(".weight").context("FP8 weight name")?,
                    layout.scale_suffix()
                );
                let scale = manifest
                    .entries
                    .get(&scale_name)
                    .context("FP8 weight missing scale")?;
                let scale_dtype = layout.scale_dtype();
                if let Some(block) = layout.block_scale() {
                    block.validate_scale(n, k, scale.dtype, &scale.shape, scale.bytes)?;
                } else {
                    ensure!(
                        scale.dtype == scale_dtype && scale.shape == layout.scale_shape(n, k),
                        "FP8 scale layout mismatch"
                    );
                }
                ensure!(
                    e.scale_name.as_ref() == Some(&scale_name),
                    "FP8 scale name mismatch"
                );
                if scale_dtype != Dtype::BF16 {
                    native += 1;
                    continue;
                }
                push_slot(name.clone(), n, k, scale_name)?;
            }
        }
        ensure!(
            manifest.entries.iter().any(|(name, entry)| {
                entry.is_linear_projection()
                    && name.starts_with(&prefix)
                    && matches!(entry.dtype, Dtype::BF16 | Dtype::F8_E4M3 | Dtype::U8)
            }),
            "missing linear layer {layer}"
        );
        let plan_shape = match format {
            LinearFormat::Fp8E4m3Block { .. } => native > 0 || !slots.is_empty(),
            LinearFormat::NvFp4 => !slots.is_empty(),
            LinearFormat::Bf16 => slots.is_empty(),
            LinearFormat::Fp8E4m3Channel => true,
        };
        let kind = if format == LinearFormat::NvFp4 {
            "NVFP4"
        } else {
            "FP8"
        };
        ensure!(
            plan_shape,
            "linear layer={layer} has {} {kind} slots for linear_format={format:?}",
            slots.len()
        );
        bytes = bytes.checked_add(255).context("arena size overflow")? & !255;
        Ok(Self {
            layer,
            prefix,
            bytes,
            slots,
        })
    }

    pub fn validate_contiguous_pair(
        &self,
        manifest: &TensorManifest,
        first: &str,
        second: &str,
    ) -> Result<([u32; 2], u64)> {
        let first_name = format!("{}{first}", self.prefix);
        let second_name = format!("{}{second}", self.prefix);
        let entry_a = manifest
            .entries
            .get(&first_name)
            .with_context(|| format!("layer {} missing manifest entry {first_name}", self.layer))?;
        let entry_b = manifest.entries.get(&second_name).with_context(|| {
            format!("layer {} missing manifest entry {second_name}", self.layer)
        })?;
        ensure!(
            entry_a.load
                && entry_b.load
                && entry_a.shard == entry_b.shard
                && entry_a.data_start == entry_b.data_start
                && entry_a.data_offsets[1] == entry_b.data_offsets[0]
                && entry_a.dtype == Dtype::BF16
                && entry_b.dtype == Dtype::BF16
                && entry_a.shape.len() == 2
                && entry_b.shape.len() == 2
                && entry_a.shape[1] == entry_b.shape[1],
            "layer {} projections {first_name} and {second_name} are not contiguous BF16 matrices with matching K in manifest",
            self.layer
        );
        let rows_a = u32::try_from(entry_a.shape[0])?;
        let rows_b = u32::try_from(entry_b.shape[0])?;
        let k = u32::try_from(entry_a.shape[1])?;
        let rows = rows_a
            .checked_add(rows_b)
            .context("fused projection output rows overflow")?;
        let bytes = (entry_a.bytes as u64)
            .checked_add(entry_b.bytes as u64)
            .context("fused projection byte span overflow")?;
        Ok(([rows, k], bytes))
    }
}

#[cfg(test)]
mod tests;
