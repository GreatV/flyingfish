//! Int8 linear with a block-diagonal regular Hadamard rotate-quant prologue.
//! `y = bf16((q(x R) @ qweight^T) * s_x * wscale)`, int32 products.
//! `R` is `kron(H4 / 2, ...)` of `group` (a power of 4).
//! Below [`TENSOR_CORE_ROWS`], `x` is f32 cast to bf16, each rotated group is an f32 dot rounded
//! back to bf16, `s_x = max(|xR|, 1e-12) / 127`, and `q` is ties-to-even of `xR / s_x`.
//! At [`TENSOR_CORE_ROWS`] and above, `x` is bf16. The fused device kernel computes the Radix-4
//! regular Hadamard transform in f32 round-to-nearest (register-resident up to `group = 256`,
//! shared-memory staged above) and quantizes `q = rint(xR * (1/s_x))` in one pass with no
//! intermediate f32 rotation buffer in global memory.
//! The int8 product is `mma.m16n8k32` on a 128×256×64 tile, 512 threads, 49,152 or 61,440 bytes dynamic smem.
//! [`linear`] is the below-[`TENSOR_CORE_ROWS`] form.
use anyhow::{Result, ensure};
use half::bf16;

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) use plan::ensure_group;
#[cfg(test)]
pub(crate) use plan::qkv_product_eligible;
#[cfg(any(test, feature = "cuda", feature = "rocm"))]
pub use plan::{ProductKernel, RotatePlan};

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use runtime::{ConvrotArgs, ConvrotFns, launch_device, load_convrot};
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) use runtime::{
    derive_rotate_plan, gate_up_product_order, launch_product, launch_rotate_quant, n_fast_product,
};

/// Row count where the device path switches to `mma.m16n8k16`.
pub const TENSOR_CORE_ROWS: usize = 17;

const H4: [[i32; 4]; 4] = [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]];

/// Entry of the regular Hadamard of `group`. `group` is a power of 4 and at least 4.
fn hadamard(group: usize, row: usize, col: usize) -> f32 {
    let mut sign = 1i32;
    let mut scale = 1.0f32;
    let mut n = group;
    let mut row = row;
    let mut col = col;
    while n > 1 {
        n /= 4;
        let rb = row / n;
        let cb = col / n;
        row %= n;
        col %= n;
        sign *= H4[rb][cb];
        scale *= 0.5;
    }
    (sign as f32) * scale
}

fn power_of_four(group: usize) -> bool {
    group >= 4 && group.is_power_of_two() && group.trailing_zeros().is_multiple_of(2)
}

/// `[rows, k]` f32 activation to per-row int8 codes and `s_x`.
fn rotate_quant(x: &[f32], k: usize, group: usize) -> Result<(Vec<i8>, Vec<f32>)> {
    ensure!(
        k > 0 && x.len().is_multiple_of(k),
        "convrot activation shape"
    );
    ensure!(
        power_of_four(group) && k.is_multiple_of(group),
        "convrot group {group} does not divide {k}"
    );
    ensure!(x.iter().all(|v| v.is_finite()), "convrot activation");
    let rows = x.len() / k;
    let mut codes = vec![0i8; rows * k];
    let mut scales = vec![0.0f32; rows];
    for row in 0..rows {
        let src = &x[row * k..(row + 1) * k];
        let mut xr = vec![bf16::ZERO; k];
        for start in (0..k).step_by(group) {
            for col in 0..group {
                let mut sum = 0.0f32;
                for i in 0..group {
                    let value = bf16::from_f32(src[start + i]).to_f32();
                    sum += value * hadamard(group, i, col);
                }
                xr[start + col] = bf16::from_f32(sum);
            }
        }
        let mut peak = 0.0f32;
        for value in &xr {
            peak = peak.max(value.to_f32().abs());
        }
        let scale = peak.max(1e-12) / 127.0;
        scales[row] = scale;
        for (i, value) in xr.iter().enumerate() {
            let quantized = (value.to_f32() / scale)
                .round_ties_even()
                .clamp(-127.0, 127.0);
            codes[row * k + i] = quantized as i8;
        }
    }
    Ok((codes, scales))
}

fn write_product_row(
    xq: &[i8],
    qweight: &[i8],
    k: usize,
    sx: f32,
    wscale: &[f32],
    dst: &mut [bf16],
) {
    for (col, dst) in dst.iter_mut().enumerate() {
        let weight = &qweight[col * k..(col + 1) * k];
        let mut acc = 0i32;
        for (a, b) in xq.iter().zip(weight) {
            acc += i32::from(*a) * i32::from(*b);
        }
        *dst = bf16::from_f32(acc as f32 * sx * wscale[col]);
    }
}

fn int8_product(
    codes: &[i8],
    scales: &[f32],
    k: usize,
    qweight: &[i8],
    n: usize,
    wscale: &[f32],
) -> Result<Vec<bf16>> {
    let rows = scales.len();
    ensure!(
        codes.len() == rows * k && qweight.len() == n * k && wscale.len() == n && n > 0,
        "convrot product shape"
    );
    ensure!(wscale.iter().all(|v| v.is_finite()), "convrot wscale");
    let mut y = vec![bf16::ZERO; rows * n];
    for row in 0..rows {
        write_product_row(
            &codes[row * k..(row + 1) * k],
            qweight,
            k,
            scales[row],
            wscale,
            &mut y[row * n..(row + 1) * n],
        );
    }
    Ok(y)
}

/// `x` is `[rows, k]` f32. `qweight` is `[n, k]` i8. `wscale` is `[n]` f32.
/// Rows at or above [`TENSOR_CORE_ROWS`] are the device kernel.
pub fn linear(
    x: &[f32],
    k: usize,
    group: usize,
    qweight: &[i8],
    n: usize,
    wscale: &[f32],
) -> Result<Vec<bf16>> {
    ensure!(
        k > 0 && x.len().is_multiple_of(k),
        "convrot activation shape"
    );
    ensure!(
        x.len() / k < TENSOR_CORE_ROWS,
        "convrot rows are the tensor-core path"
    );
    let (codes, scales) = rotate_quant(x, k, group)?;
    int8_product(&codes, &scales, k, qweight, n, wscale)
}

#[cfg(any(test, feature = "cuda", feature = "rocm"))]
mod plan {
    use super::{TENSOR_CORE_ROWS, power_of_four};
    use anyhow::{Context, Result, ensure};

    /// Static shared bytes reserved for warp-peak reduction in the fused FWHT kernels (`32 * f32`).
    const FWHT_PEAK_SMEM_BYTES: usize = 128;

    /// Dynamic shared bytes available to the shared-memory FWHT kernel, 16-byte aligned.
    pub(super) fn fwht_max_dynamic_smem(optin: usize) -> Result<u32> {
        let avail = optin.saturating_sub(FWHT_PEAK_SMEM_BYTES) / 16 * 16;
        ensure!(avail >= 16, "convrot opt-in shared memory {optin}");
        u32::try_from(avail).context("convrot opt-in shared memory")
    }

    /// Validates that `group` is a supported power of 4 and fits `optin` when staged in shared memory.
    pub(crate) fn ensure_group(group: u32, optin: usize) -> Result<()> {
        let g = usize::try_from(group)?;
        ensure!(
            power_of_four(g),
            "convrot group {group} is not a power of 4"
        );
        if g > 256 {
            let need = g.checked_mul(4).context("convrot group smem")?;
            let avail = usize::try_from(fwht_max_dynamic_smem(optin)?)?;
            ensure!(
                need <= avail,
                "convrot group {group} requires {need} shared bytes (available {avail})"
            );
        }
        Ok(())
    }

    /// Fused 1-pass Radix-4 FWHT + quantize execution plan, derived at setup from hardware resources.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum RotatePlan {
        /// Register-resident (`group <= 256`, `chunks_per_warp ∈ {1, 2, 4}`, `<= 128 B` static smem).
        Register { chunks_per_warp: u8, threads: u32 },
        /// Shared-memory staged (`group > 256` or `k` beyond register capacity; `smem_bytes = k * 4`).
        Shared { threads: u32, smem_bytes: u32 },
    }

    impl RotatePlan {
        pub(super) const fn symbol_name(self, fuse_silu: bool) -> &'static str {
            match (self, fuse_silu) {
                (
                    Self::Register {
                        chunks_per_warp: 1, ..
                    },
                    false,
                ) => "convrot_fwht_quantize_1",
                (
                    Self::Register {
                        chunks_per_warp: 2, ..
                    },
                    false,
                ) => "convrot_fwht_quantize_2",
                (
                    Self::Register {
                        chunks_per_warp: 4, ..
                    },
                    false,
                ) => "convrot_fwht_quantize_4",
                (
                    Self::Register {
                        chunks_per_warp: 1, ..
                    },
                    true,
                ) => "convrot_fwht_quantize_silu_1",
                (
                    Self::Register {
                        chunks_per_warp: 2, ..
                    },
                    true,
                ) => "convrot_fwht_quantize_silu_2",
                (
                    Self::Register {
                        chunks_per_warp: 4, ..
                    },
                    true,
                ) => "convrot_fwht_quantize_silu_4",
                (Self::Shared { .. }, false) => "convrot_fwht_quantize_smem",
                (Self::Shared { .. }, true) => "convrot_fwht_quantize_silu_smem",
                _ => unreachable!(),
            }
        }
    }

    /// Derives the fused FWHT plan from detected device properties and per-variant `(chunks_per_warp, threads, local_bytes, active_ctas)`.
    pub(super) fn select_rotate_plan(
        info: &crate::backend::setup::DeviceInfo,
        k: usize,
        group: usize,
        reg_candidates: &[(u8, u32, i32, u32)],
    ) -> Result<RotatePlan> {
        ensure!(
            info.warp == 32 && info.max_threads >= 32,
            "convrot FWHT requires warp32 device (warp={} max_threads={})",
            info.warp,
            info.max_threads
        );
        ensure!(
            power_of_four(group) && k > 0 && k.is_multiple_of(group) && k.is_multiple_of(8),
            "convrot FWHT shape k={k} group={group}"
        );
        let max_warps = ((info.max_threads / 32) as usize).min(32);
        let chunks = k.div_ceil(256);
        if group <= 256 {
            let mut best = None;
            for &(chunks_per_warp, threads, local, active) in reg_candidates {
                if !matches!(chunks_per_warp, 1 | 2 | 4)
                    || local != 0
                    || active == 0
                    || threads == 0
                    || !threads.is_multiple_of(32)
                    || threads as usize > max_warps * 32
                {
                    continue;
                }
                let warps = (threads as usize) / 32;
                if chunks > usize::from(chunks_per_warp) * warps {
                    continue;
                }
                let score = (
                    u64::from(active) * (chunks as u64) * u64::from(4 / chunks_per_warp),
                    active >= 2,
                    std::cmp::Reverse(chunks_per_warp),
                    active,
                );
                let plan = RotatePlan::Register {
                    chunks_per_warp,
                    threads,
                };
                if best.is_none_or(|(prev, _)| score > prev) {
                    best = Some((score, plan));
                }
            }
            if let Some((_, plan)) = best {
                return Ok(plan);
            }
        }
        let avail = usize::try_from(fwht_max_dynamic_smem(info.optin_shared_bytes)?)?;
        let need = k.checked_mul(4).context("convrot FWHT smem")?;
        ensure!(
            need <= avail,
            "convrot FWHT k={k} group={group} requires {need} shared bytes (available {avail})"
        );
        let target_warps = if need * 2 <= avail {
            chunks.clamp(1, 8)
        } else {
            chunks.clamp(1, 16)
        }
        .min(max_warps);
        Ok(RotatePlan::Shared {
            threads: u32::try_from(target_warps * 32)?,
            smem_bytes: u32::try_from(need)?,
        })
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum ProductKernel {
        NFast,
        MFastLdsm {
            stages: u8,
        },
        MFastStriped {
            tiles: u32,
            stripes: u32,
            one_barrier: bool,
            stages: u8,
        },
        NFastLdsm,
        NFastSwizzled {
            stages: u8,
        },
    }

    impl ProductKernel {
        pub(super) fn shared_mem_bytes(
            self,
            arch: &crate::backend::setup::DeviceArchitecture,
        ) -> u32 {
            match arch {
                crate::backend::setup::DeviceArchitecture::Cuda(_) => match self {
                    Self::MFastStriped {
                        one_barrier: true, ..
                    } => 2 * 24_576,
                    Self::MFastLdsm { stages }
                    | Self::MFastStriped { stages, .. }
                    | Self::NFastSwizzled { stages } => u32::from(stages) * 24_576,
                    Self::NFast | Self::NFastLdsm => 61_440,
                },
                crate::backend::setup::DeviceArchitecture::Hip(_) => match self {
                    Self::NFast | Self::MFastLdsm { .. } | Self::MFastStriped { .. } => 32_768,
                    Self::NFastLdsm | Self::NFastSwizzled { .. } => 49_152,
                },
                crate::backend::setup::DeviceArchitecture::Tpu(_) => 0,
            }
        }

        pub(crate) fn tile_dims(
            self,
            arch: &crate::backend::setup::DeviceArchitecture,
        ) -> (u32, u32) {
            match arch {
                crate::backend::setup::DeviceArchitecture::Cuda(_) => (128, 256),
                crate::backend::setup::DeviceArchitecture::Hip(_) => match self {
                    Self::NFast | Self::MFastLdsm { .. } | Self::MFastStriped { .. } => (128, 128),
                    Self::NFastLdsm | Self::NFastSwizzled { .. } => (128, 256),
                },
                crate::backend::setup::DeviceArchitecture::Tpu(_) => (0, 0),
            }
        }

        pub(super) fn threads(self, arch: &crate::backend::setup::DeviceArchitecture) -> u32 {
            match arch {
                crate::backend::setup::DeviceArchitecture::Cuda(_) => 512,
                crate::backend::setup::DeviceArchitecture::Hip(_) => match self {
                    Self::NFast | Self::MFastLdsm { .. } | Self::MFastStriped { .. } => 256,
                    Self::NFastLdsm | Self::NFastSwizzled { .. } => 512,
                },
                crate::backend::setup::DeviceArchitecture::Tpu(_) => 0,
            }
        }

        pub(super) fn grid(
            self,
            arch: &crate::backend::setup::DeviceArchitecture,
            rows: u32,
            n: u32,
        ) -> (u32, u32, u32) {
            let (bm, bn) = self.tile_dims(arch);
            match self {
                Self::MFastStriped { tiles, stripes, .. } => (tiles, n.div_ceil(bn), stripes),
                Self::MFastLdsm { .. } => (rows.div_ceil(bm), n.div_ceil(bn), 1),
                Self::NFast | Self::NFastLdsm | Self::NFastSwizzled { .. } => {
                    (n.div_ceil(bn), rows.div_ceil(bm), 1)
                }
            }
        }

        pub(super) fn check_grid(
            self,
            arch: &crate::backend::setup::DeviceArchitecture,
            rows: usize,
            n: usize,
            limits: [u32; 3],
        ) -> Result<()> {
            let rows = u32::try_from(rows)?;
            let (x, y, z) = self.grid(arch, rows, u32::try_from(n)?);
            ensure!(
                x > 0 && x <= limits[0] && y > 0 && y <= limits[1] && z > 0 && z <= limits[2],
                "ConvRot {self:?} grid ({x}, {y}, {z}) exceeds device limits {limits:?}"
            );
            if let Self::MFastStriped { tiles, stripes, .. } = self {
                let bm = self.tile_dims(arch).0;
                let m_tiles = rows.div_ceil(bm);
                // The stripe entry computes the origin of padded CTAs in u32 before its row guard.
                ensure!(
                    tiles <= m_tiles
                        && stripes == m_tiles.div_ceil(tiles)
                        && (u64::from(tiles) * u64::from(stripes) - 1) <= u64::from(u32::MAX / bm),
                    "ConvRot striped grid {self:?} exceeds the row tile extent for {rows} rows"
                );
            }
            Ok(())
        }

        pub(super) fn qualify_one_barrier(&mut self, two_ctas: usize, one_ctas: Option<usize>) {
            if let Self::MFastStriped { one_barrier, .. } = self {
                *one_barrier &= two_ctas > 0 && one_ctas == Some(two_ctas);
            }
        }

        #[cfg(any(feature = "cuda", feature = "rocm"))]
        pub(super) fn resource_limits(
            self,
            arch: &crate::backend::setup::DeviceArchitecture,
        ) -> (i32, u32) {
            match arch {
                crate::backend::setup::DeviceArchitecture::Cuda(_) => (124, 1),
                crate::backend::setup::DeviceArchitecture::Hip(_) => match self {
                    Self::NFast | Self::MFastLdsm { .. } | Self::MFastStriped { .. } => (216, 2),
                    Self::NFastLdsm | Self::NFastSwizzled { .. } => (216, 1),
                },
                crate::backend::setup::DeviceArchitecture::Tpu(_) => (0, 0),
            }
        }

        pub(super) const ONE_BARRIER_SYMBOL: &'static str = "convrot_product_m_fast_one_barrier";

        /// Kernel entry symbol for `arch`.
        pub(crate) fn symbol_name_for(
            self,
            arch: &crate::backend::setup::DeviceArchitecture,
        ) -> &'static str {
            match self {
                Self::NFast => "convrot_product",
                Self::MFastStriped {
                    one_barrier: true, ..
                } => Self::ONE_BARRIER_SYMBOL,
                Self::MFastLdsm { stages } | Self::MFastStriped { stages, .. } => match arch {
                    crate::backend::setup::DeviceArchitecture::Cuda(sm) if *sm >= 80 => {
                        match stages {
                            2 => "convrot_product_m_fast_s2",
                            3 => "convrot_product_m_fast_s3",
                            4 => "convrot_product_m_fast_s4",
                            _ => "convrot_product_m_fast_unsupported",
                        }
                    }
                    crate::backend::setup::DeviceArchitecture::Hip(_) => "convrot_product_m_fast",
                    crate::backend::setup::DeviceArchitecture::Cuda(_)
                    | crate::backend::setup::DeviceArchitecture::Tpu(_) => {
                        "convrot_product_m_fast_unsupported"
                    }
                },
                Self::NFastLdsm => "convrot_product_n_fast_ldsm",
                Self::NFastSwizzled { stages: 2 } => "convrot_product_n_fast_swizzled",
                Self::NFastSwizzled { stages: 3 } => "convrot_product_n_fast_swizzled_s3",
                Self::NFastSwizzled { stages: 4 } => "convrot_product_n_fast_swizzled_s4",
                Self::NFastSwizzled { .. } => "convrot_product_n_fast_swizzled_unsupported",
            }
        }
    }

    pub(super) fn arch_supported(arch: &crate::backend::setup::DeviceArchitecture) -> bool {
        use crate::backend::setup::DeviceArchitecture::{Cuda, Hip, Tpu};
        match arch {
            Cuda(sm) => *sm >= 80,
            Hip(gfx) => gfx.starts_with("gfx11"),
            Tpu(_) => false,
        }
    }

    pub(super) fn product_extents_fit(rows: usize, k: usize, n: usize) -> bool {
        // A signed I8 product is at most 128². I32 extents bound all I8/BF16 byte offsets in i64.
        rows > 0
            && rows <= i32::MAX as usize
            && n > 0
            && n <= i32::MAX as usize
            && k > 0
            && k.is_multiple_of(64)
            && k <= i32::MAX as usize / (128 * 128)
    }

    pub(crate) fn qkv_product_eligible(
        info: &crate::backend::setup::DeviceInfo,
        rows: usize,
        (k, n): (usize, usize),
    ) -> bool {
        let product = ProductKernel::NFastLdsm;
        if !arch_supported(&info.arch)
            || info.warp != 32
            || info.sms == 0
            || info.max_threads < product.threads(&info.arch)
            || info.optin_shared_bytes.min(info.sm_shared_bytes)
                < product.shared_mem_bytes(&info.arch) as usize
            || rows < TENSOR_CORE_ROWS
            || !product_extents_fit(rows, k, n)
            || k.checked_mul(n).is_none_or(|bytes| bytes > info.l2_bytes)
        {
            return false;
        }
        let (bm, bn) = product.tile_dims(&info.arch);
        let (_, base_bn) = ProductKernel::NFast.tile_dims(&info.arch);
        if bn == base_bn {
            return true;
        }
        let wide_tiles = n.div_ceil(bn as usize);
        let base_tiles = n.div_ceil(base_bn as usize);
        // Equal padded columns, fewer A-panel reads, and at least one wide CTA per CU.
        wide_tiles * bn as usize == base_tiles * base_bn as usize
            && rows.div_ceil(bm as usize).saturating_mul(wide_tiles) >= info.sms
    }

    /// Maximum M-fast pipeline stages fitting `info.optin_shared_bytes` (`2..=4` on CUDA sm80+, `2` on gfx11).
    pub(super) fn m_fast_stage(info: &crate::backend::setup::DeviceInfo) -> Option<u8> {
        use crate::backend::setup::DeviceArchitecture::Cuda;
        if info.warp != 32 || info.sms == 0 {
            return None;
        }
        match &info.arch {
            Cuda(sm) if *sm >= 80 => [4u8, 3, 2].into_iter().find(|&stages| {
                info.optin_shared_bytes
                    >= ProductKernel::MFastLdsm { stages }.shared_mem_bytes(&info.arch) as usize
            }),
            arch if arch_supported(arch) => (info.optin_shared_bytes
                >= ProductKernel::MFastLdsm { stages: 2 }.shared_mem_bytes(arch) as usize)
                .then_some(2),
            _ => None,
        }
    }

    fn n_fast_fallback(
        info: &crate::backend::setup::DeviceInfo,
        rows: usize,
        dims: (usize, usize),
    ) -> ProductKernel {
        if let Some(stages) = n_fast_swizzle_stage(info, rows, dims) {
            ProductKernel::NFastSwizzled { stages }
        } else if qkv_product_eligible(info, rows, dims) {
            ProductKernel::NFastLdsm
        } else {
            ProductKernel::NFast
        }
    }

    pub(super) fn gate_up_products(
        info: &crate::backend::setup::DeviceInfo,
        active_ctas: usize,
        row_counts: [usize; 2],
        (k, n): (usize, usize),
        stages: u8,
    ) -> [ProductKernel; 2] {
        let l2 = info.l2_bytes;
        let ldsm = ProductKernel::MFastLdsm { stages };
        if !arch_supported(&info.arch)
            || info.warp != 32
            || info.sms == 0
            || info.max_threads < ldsm.threads(&info.arch)
            || info.optin_shared_bytes < ldsm.shared_mem_bytes(&info.arch) as usize
            || active_ctas == 0
            || !product_extents_fit(row_counts[0].max(row_counts[1]), k, n)
            || n.saturating_mul(k) <= l2
        {
            return row_counts.map(|rows| n_fast_fallback(info, rows, (k, n)));
        }
        let wave = info.sms.saturating_mul(active_ctas);
        let (bm_u32, bn_u32) = ldsm.tile_dims(&info.arch);
        let (bm, bn) = (bm_u32 as usize, bn_u32 as usize);
        let n_tiles = n.div_ceil(bn);
        let working_set = |rows: usize, m_tiles: usize| {
            let ctas = wave.min(m_tiles * n_tiles);
            let columns = ((ctas + m_tiles - 1).div_ceil(m_tiles) * bn).min(n);
            let output_bytes = ctas * bm * bn * 2;
            let scale_bytes = (rows + columns) * size_of::<f32>();
            (rows + columns) * k + output_bytes + scale_bytes
        };
        row_counts.map(|rows| {
            let m_tiles = rows.div_ceil(bm);
            if m_tiles < 2 {
                return n_fast_fallback(info, rows, (k, n));
            }
            if working_set(rows, m_tiles) < l2 {
                return ldsm;
            }
            if rows.saturating_mul(k) > l2 {
                for stripes in 2..=m_tiles.min(u16::MAX as usize) {
                    let tiles = m_tiles.div_ceil(stripes);
                    if tiles < 2 || tiles * n_tiles < wave {
                        break;
                    }
                    // A wave straddles at most two stripes.
                    if working_set(tiles * bm, tiles) < l2 / 2 {
                        // Deeper pipelines retain their stages when the final stripe has padded CTAs.
                        let one_barrier = info.arch
                            == crate::backend::setup::DeviceArchitecture::Cuda(120)
                            && (stages == 2 || m_tiles.is_multiple_of(tiles));
                        return ProductKernel::MFastStriped {
                            tiles: tiles as u32,
                            stripes: m_tiles.div_ceil(tiles) as u32,
                            one_barrier,
                            stages: if one_barrier { 2 } else { stages },
                        };
                    }
                }
            }
            n_fast_fallback(info, rows, (k, n))
        })
    }

    pub(super) fn n_fast_swizzle_stage(
        info: &crate::backend::setup::DeviceInfo,
        rows: usize,
        (k, n): (usize, usize),
    ) -> Option<u8> {
        let stages: &[u8] = match info.arch {
            crate::backend::setup::DeviceArchitecture::Cuda(sm) if sm >= 80 => &[4, 3, 2],
            crate::backend::setup::DeviceArchitecture::Cuda(sm) if sm >= 75 => &[2],
            _ => return None,
        };
        if info.warp != 32
            || info.sms == 0
            || rows < TENSOR_CORE_ROWS
            || k < 64
            || !k.is_multiple_of(64)
            || n == 0
        {
            return None;
        }
        stages.iter().copied().find(|&stages| {
            info.optin_shared_bytes
                >= ProductKernel::NFastSwizzled { stages }.shared_mem_bytes(&info.arch) as usize
        })
    }

    #[cfg(any(test, feature = "cuda"))]
    pub(super) const SM90_CONVROT_SYMBOL: &str = "convrot_product_sm90_wgmma";
    #[cfg(any(test, feature = "cuda"))]
    pub(super) const SM90_CONVROT_SMEM_BYTES: u32 = 196_736;

    #[cfg(any(test, feature = "cuda"))]
    pub(super) fn sm90_convrot_eligible(
        arch: &crate::backend::setup::DeviceArchitecture,
        optin_shared_bytes: usize,
    ) -> bool {
        *arch == crate::backend::setup::DeviceArchitecture::Cuda(90)
            && optin_shared_bytes >= SM90_CONVROT_SMEM_BYTES as usize
    }

    #[cfg(any(test, feature = "cuda"))]
    pub(super) fn sm90_tma_2d_geometry(
        base: u64,
        cols: usize,
        rows: usize,
        box_rows: u32,
    ) -> Result<([u64; 2], [u64; 1], [u32; 2])> {
        ensure!(
            base != 0 && base.is_multiple_of(16),
            "sm90 ConvRot TMA base 0x{base:x} is not 16-byte aligned"
        );
        ensure!(
            cols > 0
                && cols <= u32::MAX as usize
                && cols.is_multiple_of(16)
                && (cols as u64) < (1u64 << 40),
            "sm90 ConvRot TMA cols {cols} violates 16B alignment or bounds"
        );
        ensure!(
            rows > 0 && rows <= u32::MAX as usize,
            "sm90 ConvRot TMA rows {rows} out of range"
        );
        ensure!(
            matches!(box_rows, 128 | 256),
            "sm90 ConvRot TMA box_rows {box_rows} must be 128 or 256"
        );
        Ok(([cols as u64, rows as u64], [cols as u64], [128, box_rows]))
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
mod runtime {
    use super::plan::{
        ProductKernel, RotatePlan, arch_supported, fwht_max_dynamic_smem, gate_up_products,
        m_fast_stage, n_fast_swizzle_stage, product_extents_fit, qkv_product_eligible,
        select_rotate_plan,
    };
    #[cfg(feature = "cuda")]
    use super::plan::{
        SM90_CONVROT_SMEM_BYTES, SM90_CONVROT_SYMBOL, sm90_convrot_eligible, sm90_tma_2d_geometry,
    };
    use super::{TENSOR_CORE_ROWS, power_of_four};
    use anyhow::{Context, Result, ensure};

    #[cfg(feature = "cuda")]
    #[repr(C, align(128))]
    #[derive(Clone, Copy)]
    pub(super) struct TensorMapArg(cudarc::driver::sys::CUtensorMap);

    #[cfg(feature = "cuda")]
    unsafe impl crate::backend::gpu::DeviceRepr for TensorMapArg {}

    #[cfg(feature = "cuda")]
    fn encode_tma_2d_u8(
        base: u64,
        cols: usize,
        rows: usize,
        box_rows: u32,
    ) -> Result<TensorMapArg> {
        use cudarc::driver::sys::{
            CUresult, CUtensorMap, CUtensorMapDataType, CUtensorMapFloatOOBfill,
            CUtensorMapInterleave, CUtensorMapL2promotion, CUtensorMapSwizzle,
            cuTensorMapEncodeTiled,
        };
        let (global_dim, global_strides, box_dim) =
            sm90_tma_2d_geometry(base, cols, rows, box_rows)?;
        let element_strides = [1u32, 1];
        let mut map = CUtensorMap { opaque: [0; 16] };
        let status = unsafe {
            cuTensorMapEncodeTiled(
                &mut map,
                CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT8,
                2,
                base as *mut std::ffi::c_void,
                global_dim.as_ptr(),
                global_strides.as_ptr(),
                box_dim.as_ptr(),
                element_strides.as_ptr(),
                CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
                CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
                CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
            )
        };
        ensure!(
            status == CUresult::CUDA_SUCCESS,
            "cuTensorMapEncodeTiled failed: {status:?}"
        );
        Ok(TensorMapArg(map))
    }

    pub struct ConvrotFns {
        module: std::sync::Arc<crate::backend::gpu::CudaModule>,
        linear: crate::backend::gpu::CudaFunction,
        fwht_reg: [[crate::backend::gpu::CudaFunction; 3]; 2],
        fwht_smem: [crate::backend::gpu::CudaFunction; 2],
        #[cfg(test)]
        pub(super) fwht_probe: [crate::backend::gpu::CudaFunction; 3],
        product: [crate::backend::gpu::CudaFunction; 2],
        arch: crate::backend::setup::DeviceArchitecture,
        striped: bool,
        m_fast: [Option<crate::backend::gpu::CudaFunction>; 3],
        m_fast_one_barrier: Option<crate::backend::gpu::CudaFunction>,
        n_fast_swizzled: [Option<crate::backend::gpu::CudaFunction>; 3],
        #[cfg(feature = "cuda")]
        sm90_wgmma: Option<crate::backend::gpu::CudaFunction>,
        optin: usize,
    }

    impl ConvrotFns {
        pub(crate) fn module(&self) -> &std::sync::Arc<crate::backend::gpu::CudaModule> {
            &self.module
        }
    }

    pub struct ConvrotArgs {
        pub x: u64,
        pub qweight: u64,
        pub wscale: u64,
        pub y: u64,
        pub codes: u64,
        pub scales: u64,
        pub rows: i32,
        pub k: i32,
        pub n: i32,
        pub group: i32,
        pub product: ProductKernel,
        pub fuse_silu: bool,
        pub rotate: Option<RotatePlan>,
    }

    fn function_attributes(
        function: &crate::backend::gpu::CudaFunction,
    ) -> Result<(i32, i32, usize)> {
        #[cfg(feature = "cuda")]
        {
            use cudarc::driver::sys::CUfunction_attribute_enum as Attr;
            let version = function.get_attribute(Attr::CU_FUNC_ATTRIBUTE_BINARY_VERSION)?;
            let regs = function.get_attribute(Attr::CU_FUNC_ATTRIBUTE_NUM_REGS)?;
            let local = function.get_attribute(Attr::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
            let static_smem = function.get_attribute(Attr::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?;
            ensure!(
                version > 0 && regs > 0 && local >= 0 && static_smem >= 0,
                "corrupt CUDA function attributes version={version} regs={regs} local={local} static_smem={static_smem}"
            );
            Ok((regs, local, usize::try_from(static_smem)?))
        }
        #[cfg(feature = "rocm")]
        {
            let regs = function.registers_per_thread()?;
            let local = function.local_size_bytes()?;
            let static_smem = function.shared_size_bytes()?;
            ensure!(
                regs > 0 && local >= 0 && static_smem >= 0,
                "corrupt HIP function attributes regs={regs} local={local} static_smem={static_smem}"
            );
            Ok((regs, local, usize::try_from(static_smem)?))
        }
    }

    fn active_blocks(
        function: &crate::backend::gpu::CudaFunction,
        threads: u32,
        shared: usize,
    ) -> Result<u32> {
        let raw = function.occupancy_max_active_blocks_per_multiprocessor(threads, shared, None)?;
        #[cfg(feature = "cuda")]
        {
            Ok(raw)
        }
        #[cfg(feature = "rocm")]
        {
            Ok(u32::try_from(raw)?)
        }
    }

    /// Validates stage count (`2..=4`) for pipelined ConvRot product variants.
    fn validate_product_stages(product: ProductKernel) -> Result<()> {
        match product {
            ProductKernel::MFastLdsm { stages }
            | ProductKernel::MFastStriped { stages, .. }
            | ProductKernel::NFastSwizzled { stages } => {
                ensure!(
                    matches!(stages, 2..=4),
                    "ConvRot {product:?} supports 2..=4 stages, got {stages}"
                );
            }
            ProductKernel::NFast | ProductKernel::NFastLdsm => {}
        }
        Ok(())
    }

    fn product_function(
        module: &std::sync::Arc<crate::backend::gpu::CudaModule>,
        arch: &crate::backend::setup::DeviceArchitecture,
        product: ProductKernel,
    ) -> Result<crate::backend::gpu::CudaFunction> {
        validate_product_stages(product)?;
        let function = module.load_function(product.symbol_name_for(arch))?;
        crate::backend::cuda::set_max_dynamic_shared_bytes(
            &function,
            product.shared_mem_bytes(arch),
        )?;
        Ok(function)
    }

    fn probe_product_stage(
        device: &crate::backend::cuda::Device,
        product: ProductKernel,
    ) -> Result<std::result::Result<usize, String>> {
        let arch = &device.info.arch;
        let smem = product.shared_mem_bytes(arch) as usize;
        let symbol = product.symbol_name_for(arch);
        let supported = arch_supported(arch)
            || matches!(
                (arch, product),
                (
                    crate::backend::setup::DeviceArchitecture::Cuda(sm),
                    ProductKernel::NFastSwizzled { stages: 2 },
                ) if *sm >= 75
            );
        ensure!(
            supported && device.info.warp == 32,
            "ConvRot {symbol} requires supported warp32 arch (arch={} warp={})",
            device.info.arch,
            device.info.warp,
        );
        validate_product_stages(product)?;
        let module = crate::backend::cuda::cubin::module(&device.ctx, "convrot")?;
        let function = module.load_function(symbol)?;
        let (regs, local, static_smem) = function_attributes(&function)?;
        let (max_regs, min_ctas) = product.resource_limits(arch);
        ensure!(
            regs <= max_regs && local == 0,
            "ConvRot {symbol} regs={regs} (limit {max_regs}) local={local}"
        );
        let total_smem = static_smem
            .checked_add(smem)
            .context("ConvRot shared memory extent overflow")?;
        if device.info.optin_shared_bytes < total_smem {
            return Ok(Err(format!(
                "optin shared bytes {} < static {static_smem} + dynamic {smem}",
                device.info.optin_shared_bytes
            )));
        }
        crate::backend::cuda::set_max_dynamic_shared_bytes(&function, u32::try_from(smem)?)?;
        let active = active_blocks(&function, product.threads(arch), smem)?;
        if active < min_ctas {
            return Ok(Err(format!(
                "{active} resident CTAs < min {min_ctas} (regs={regs} local={local} static={static_smem} dynamic={smem})"
            )));
        }
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "CONVROT_PRODUCT_RESOURCE kernel={symbol} regs={regs} local={local} static_smem={static_smem} dynamic_smem={smem} active_ctas={active}"
            );
        }
        Ok(Ok(usize::try_from(active)?))
    }

    pub(super) fn product_residency(
        device: &crate::backend::cuda::Device,
        product: ProductKernel,
    ) -> Result<Option<usize>> {
        match probe_product_stage(device, product)? {
            Ok(active) => Ok(Some(active)),
            Err(reason) => {
                if crate::backend::diagnostics_enabled() {
                    let kind = if matches!(product, ProductKernel::MFastStriped { .. }) {
                        "CONVROT_M_FAST_DECLINE"
                    } else {
                        "CONVROT_N_FAST_DECLINE"
                    };
                    eprintln!(
                        "{kind} kernel={} reason={reason}",
                        product.symbol_name_for(&device.info.arch)
                    );
                }
                Ok(None)
            }
        }
    }

    pub(crate) fn n_fast_product(
        device: &crate::backend::cuda::Device,
        rows: usize,
        dims: (usize, usize),
    ) -> Result<ProductKernel> {
        if rows < TENSOR_CORE_ROWS {
            return Ok(ProductKernel::NFast);
        }
        ensure!(
            product_extents_fit(rows, dims.0, dims.1),
            "ConvRot product exceeds signed dot or tensor extents: rows={rows} dims={dims:?}"
        );
        let info = &device.info;
        let checked = |product: ProductKernel| -> Result<ProductKernel> {
            product.check_grid(
                &info.arch,
                rows,
                dims.1,
                crate::backend::cuda::max_grid_dim(&device.ctx)?,
            )?;
            Ok(product)
        };
        if let Some(max_stages) = n_fast_swizzle_stage(info, rows, dims) {
            for stages in [4u8, 3, 2].into_iter().filter(|&s| s <= max_stages) {
                let kernel = ProductKernel::NFastSwizzled { stages };
                if product_residency(device, kernel)?.is_some() {
                    return checked(kernel);
                }
            }
        } else if crate::backend::diagnostics_enabled() {
            eprintln!(
                "CONVROT_N_FAST_DECLINE stage=all arch={} warp={} optin={} rows={} dims={dims:?}",
                info.arch, info.warp, info.optin_shared_bytes, rows
            );
        }
        if qkv_product_eligible(info, rows, dims)
            && product_residency(device, ProductKernel::NFastLdsm)?.is_some()
        {
            return checked(ProductKernel::NFastLdsm);
        }
        checked(ProductKernel::NFast)
    }

    pub(crate) fn gate_up_product_order(
        device: &crate::backend::cuda::Device,
        row_counts: [usize; 2],
        (k, n): (usize, usize),
    ) -> Result<[ProductKernel; 2]> {
        let info = &device.info;
        let rows = row_counts[0].max(row_counts[1]);
        ensure!(
            rows < TENSOR_CORE_ROWS || product_extents_fit(rows, k, n),
            "ConvRot gate/up exceeds signed dot or tensor extents: row_counts={row_counts:?} k={k} n={n}"
        );
        let mut selected = [ProductKernel::NFast; 2];
        if n.saturating_mul(k) > info.l2_bytes
            && let Some(max_stages) = m_fast_stage(info)
        {
            let stages_to_try: &[u8] = if matches!(
                info.arch,
                crate::backend::setup::DeviceArchitecture::Cuda(sm) if sm >= 80
            ) {
                &[4, 3, 2]
            } else {
                &[2]
            };
            for &stages in stages_to_try.iter().filter(|&&s| s <= max_stages) {
                let probe = ProductKernel::MFastLdsm { stages };
                match probe_product_stage(device, probe)? {
                    Ok(active) => {
                        let mut candidate =
                            gate_up_products(info, active, row_counts, (k, n), stages);
                        if let Some(&kernel) = candidate.iter().find(|p| {
                            matches!(
                                p,
                                ProductKernel::MFastStriped {
                                    one_barrier: true,
                                    ..
                                }
                            )
                        }) {
                            let limits = crate::backend::cuda::max_grid_dim(&device.ctx)?;
                            let one_ctas = product_residency(device, kernel)?;
                            for (product, rows) in candidate.iter_mut().zip(row_counts) {
                                if matches!(
                                    product,
                                    ProductKernel::MFastStriped {
                                        one_barrier: true,
                                        ..
                                    }
                                ) {
                                    product.check_grid(&info.arch, rows, n, limits)?;
                                    product.qualify_one_barrier(active, one_ctas);
                                    if let ProductKernel::MFastStriped {
                                        one_barrier: false,
                                        stages: selected,
                                        ..
                                    } = product
                                    {
                                        *selected = stages;
                                    }
                                }
                            }
                        }
                        selected = candidate;
                        break;
                    }
                    Err(reason) if crate::backend::diagnostics_enabled() => {
                        eprintln!(
                            "CONVROT_M_FAST_DECLINE kernel={} reason={reason}",
                            probe.symbol_name_for(&info.arch)
                        );
                    }
                    Err(_) => {}
                }
            }
        }
        for (slot, rows) in selected.iter_mut().zip(row_counts) {
            if rows >= TENSOR_CORE_ROWS
                && !matches!(
                    *slot,
                    ProductKernel::MFastLdsm { .. } | ProductKernel::MFastStriped { .. }
                )
            {
                *slot = n_fast_product(device, rows, (k, n))?;
            }
        }
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "CONVROT_GATE_UP_SELECT row_counts={row_counts:?} k={k} n={n} l2_bytes={} products={selected:?}",
                info.l2_bytes
            );
        }
        Ok(selected)
    }

    const FWHT_REG_NAMES: [[&str; 3]; 2] = [
        [
            "convrot_fwht_quantize_1",
            "convrot_fwht_quantize_2",
            "convrot_fwht_quantize_4",
        ],
        [
            "convrot_fwht_quantize_silu_1",
            "convrot_fwht_quantize_silu_2",
            "convrot_fwht_quantize_silu_4",
        ],
    ];

    const FWHT_SMEM_NAMES: [&str; 2] = [
        "convrot_fwht_quantize_smem",
        "convrot_fwht_quantize_silu_smem",
    ];

    #[cfg(test)]
    const FWHT_PROBE_NAMES: [&str; 3] = [
        "convrot_fwht_quantize_probe",
        "convrot_fwht_quantize_silu_probe",
        "convrot_fwht_quantize_smem_probe",
    ];

    /// Derives the fused 1-pass Radix-4 FWHT + quantize plan once at setup from hardware resources.
    pub(crate) fn derive_rotate_plan(
        device: &crate::backend::cuda::Device,
        k: usize,
        group: usize,
        fuse_silu: bool,
    ) -> Result<RotatePlan> {
        let info = &device.info;
        ensure!(
            info.warp == 32 && info.max_threads >= 32,
            "convrot FWHT requires warp32 device (warp={} max_threads={})",
            info.warp,
            info.max_threads
        );
        ensure!(
            power_of_four(group) && k > 0 && k.is_multiple_of(group) && k.is_multiple_of(8),
            "convrot FWHT shape k={k} group={group}"
        );
        let module = crate::backend::cuda::cubin::module(&device.ctx, "convrot")?;
        let silu = usize::from(fuse_silu);
        let max_warps = ((info.max_threads / 32) as usize).min(32);
        let chunks = k.div_ceil(256);
        let mut reg_candidates = Vec::new();
        if group <= 256 {
            for (idx, chunks_per_warp) in [1u8, 2, 4].into_iter().enumerate() {
                let warps = chunks.div_ceil(usize::from(chunks_per_warp));
                if warps > max_warps {
                    continue;
                }
                let threads = u32::try_from(warps * 32)?;
                let name = FWHT_REG_NAMES[silu][idx];
                let function = module.load_function(name)?;
                let (regs, local, _) = function_attributes(&function)?;
                let active = active_blocks(&function, threads, 0)?;
                if crate::backend::diagnostics_enabled() {
                    eprintln!(
                        "CONVROT_FWHT_CANDIDATE kernel={name} k={k} group={group} threads={threads} regs={regs} local={local} active_ctas={active}"
                    );
                }
                reg_candidates.push((chunks_per_warp, threads, local, active));
            }
        }
        let plan = select_rotate_plan(info, k, group, &reg_candidates)?;
        if let RotatePlan::Shared {
            threads,
            smem_bytes,
        } = plan
        {
            let name = FWHT_SMEM_NAMES[silu];
            let function = module.load_function(name)?;
            crate::backend::cuda::set_max_dynamic_shared_bytes(
                &function,
                fwht_max_dynamic_smem(info.optin_shared_bytes)?,
            )?;
            let (regs, local, _) = function_attributes(&function)?;
            let active = active_blocks(&function, threads, smem_bytes as usize)?;
            ensure!(
                local == 0 && active >= 1,
                "ConvRot {name} regs={regs} local={local} active_ctas={active}"
            );
            if crate::backend::diagnostics_enabled() {
                eprintln!(
                    "CONVROT_FWHT_CANDIDATE kernel={name} k={k} group={group} threads={threads} smem={smem_bytes} regs={regs} local={local} active_ctas={active}"
                );
            }
        }
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "CONVROT_FWHT_SELECT k={k} group={group} silu={fuse_silu} kernel={} plan={plan:?}",
                plan.symbol_name(fuse_silu)
            );
        }
        Ok(plan)
    }

    /// Loads and validates one staged product kernel when `optin` fits static + dynamic shared memory.
    fn load_staged_slot(
        module: &std::sync::Arc<crate::backend::gpu::CudaModule>,
        arch: &crate::backend::setup::DeviceArchitecture,
        optin: usize,
        kernel: ProductKernel,
    ) -> Result<Option<crate::backend::gpu::CudaFunction>> {
        let symbol = kernel.symbol_name_for(arch);
        let function = module.load_function(symbol)?;
        let (regs, local, static_smem) = function_attributes(&function)?;
        let (max_regs, _) = kernel.resource_limits(arch);
        ensure!(
            regs <= max_regs && local == 0,
            "ConvRot {symbol} regs={regs} local={local}"
        );
        let needed = static_smem
            .checked_add(kernel.shared_mem_bytes(arch) as usize)
            .context("ConvRot shared memory extent overflow")?;
        if optin < needed {
            return Ok(None);
        }
        crate::backend::cuda::set_max_dynamic_shared_bytes(
            &function,
            kernel.shared_mem_bytes(arch),
        )?;
        Ok(Some(function))
    }

    /// Loads the `2..=4`-stage family produced by `make_kernel`.
    fn load_staged_products(
        module: &std::sync::Arc<crate::backend::gpu::CudaModule>,
        arch: &crate::backend::setup::DeviceArchitecture,
        optin: usize,
        make_kernel: impl Fn(u8) -> ProductKernel,
    ) -> Result<[Option<crate::backend::gpu::CudaFunction>; 3]> {
        let mut slots = [None, None, None];
        for (slot, stages) in slots.iter_mut().zip([2u8, 3, 4]) {
            *slot = load_staged_slot(module, arch, optin, make_kernel(stages))?;
        }
        Ok(slots)
    }

    pub fn load_convrot(
        ctx: &std::sync::Arc<crate::backend::gpu::CudaContext>,
    ) -> Result<ConvrotFns> {
        #[cfg(feature = "rocm")]
        ctx.require_wmma()?;
        let arch = {
            #[cfg(feature = "cuda")]
            {
                crate::backend::setup::DeviceArchitecture::Cuda(
                    crate::backend::cuda::cubin::capability(ctx)?,
                )
            }
            #[cfg(feature = "rocm")]
            {
                crate::backend::setup::DeviceArchitecture::Hip(ctx.architecture().to_owned())
            }
        };
        let module = crate::backend::cuda::cubin::module(ctx, "convrot")?;
        let product = [
            product_function(&module, &arch, ProductKernel::NFast)?,
            product_function(&module, &arch, ProductKernel::NFastLdsm)?,
        ];
        #[cfg(feature = "cuda")]
        let binary_version = {
            let version = product[0].get_attribute(
                cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_BINARY_VERSION,
            )?;
            ensure!(version > 0, "corrupt ConvRot binary version {version}");
            version
        };
        let (striped, sm120_binary) = {
            #[cfg(feature = "cuda")]
            {
                (binary_version >= 80, binary_version == 120)
            }
            #[cfg(feature = "rocm")]
            {
                (ctx.architecture().starts_with("gfx11"), false)
            }
        };
        let fwht_reg = [
            [
                module.load_function(FWHT_REG_NAMES[0][0])?,
                module.load_function(FWHT_REG_NAMES[0][1])?,
                module.load_function(FWHT_REG_NAMES[0][2])?,
            ],
            [
                module.load_function(FWHT_REG_NAMES[1][0])?,
                module.load_function(FWHT_REG_NAMES[1][1])?,
                module.load_function(FWHT_REG_NAMES[1][2])?,
            ],
        ];
        let fwht_smem = [
            module.load_function(FWHT_SMEM_NAMES[0])?,
            module.load_function(FWHT_SMEM_NAMES[1])?,
        ];
        let optin = crate::backend::cuda::optin_shared_bytes(ctx)?;
        let fwht_dyn = fwht_max_dynamic_smem(optin)?;
        for function in &fwht_smem {
            crate::backend::cuda::set_max_dynamic_shared_bytes(function, fwht_dyn)?;
        }
        #[cfg(test)]
        let fwht_probe = {
            let smem = module.load_function(FWHT_PROBE_NAMES[2])?;
            crate::backend::cuda::set_max_dynamic_shared_bytes(&smem, fwht_dyn)?;
            [
                module.load_function(FWHT_PROBE_NAMES[0])?,
                module.load_function(FWHT_PROBE_NAMES[1])?,
                smem,
            ]
        };
        let m_fast = match &arch {
            crate::backend::setup::DeviceArchitecture::Cuda(sm) if *sm >= 80 && striped => {
                load_staged_products(&module, &arch, optin, |stages| ProductKernel::MFastLdsm {
                    stages,
                })?
            }
            crate::backend::setup::DeviceArchitecture::Hip(gfx)
                if gfx.starts_with("gfx11") && striped =>
            {
                [
                    load_staged_slot(
                        &module,
                        &arch,
                        optin,
                        ProductKernel::MFastLdsm { stages: 2 },
                    )?,
                    None,
                    None,
                ]
            }
            _ => [None, None, None],
        };
        let n_fast_swizzled = {
            #[cfg(feature = "cuda")]
            {
                match arch {
                    crate::backend::setup::DeviceArchitecture::Cuda(sm)
                        if sm >= 80 && binary_version >= 80 =>
                    {
                        load_staged_products(&module, &arch, optin, |stages| {
                            ProductKernel::NFastSwizzled { stages }
                        })?
                    }
                    crate::backend::setup::DeviceArchitecture::Cuda(sm)
                        if sm >= 75 && binary_version >= 75 =>
                    {
                        [
                            load_staged_slot(
                                &module,
                                &arch,
                                optin,
                                ProductKernel::NFastSwizzled { stages: 2 },
                            )?,
                            None,
                            None,
                        ]
                    }
                    _ => [None, None, None],
                }
            }
            #[cfg(feature = "rocm")]
            {
                [None, None, None]
            }
        };
        let m_fast_one_barrier =
            if arch == crate::backend::setup::DeviceArchitecture::Cuda(120) && sm120_binary {
                let f = module.load_function(ProductKernel::ONE_BARRIER_SYMBOL)?;
                crate::backend::cuda::set_max_dynamic_shared_bytes(
                    &f,
                    ProductKernel::MFastLdsm { stages: 2 }.shared_mem_bytes(&arch),
                )?;
                Some(f)
            } else {
                None
            };
        #[cfg(feature = "cuda")]
        let sm90_wgmma = if sm90_convrot_eligible(&arch, optin) {
            let sm90_mod = crate::backend::cuda::cubin::module(ctx, "convrot_sm90")?;
            let f = sm90_mod.load_function(SM90_CONVROT_SYMBOL)?;
            let (regs, local, static_smem) = function_attributes(&f)?;
            ensure!(
                local == 0 && (1..=255).contains(&regs),
                "ConvRot {SM90_CONVROT_SYMBOL} regs={regs} local={local}"
            );
            let total_smem = static_smem
                .checked_add(SM90_CONVROT_SMEM_BYTES as usize)
                .context("ConvRot sm90 shared memory extent overflow")?;
            ensure!(
                optin >= total_smem,
                "ConvRot {SM90_CONVROT_SYMBOL} optin {optin} < {total_smem}"
            );
            crate::backend::cuda::set_max_dynamic_shared_bytes(&f, SM90_CONVROT_SMEM_BYTES)?;
            let active = active_blocks(&f, 384, SM90_CONVROT_SMEM_BYTES as usize)?;
            ensure!(
                active >= 1,
                "ConvRot {SM90_CONVROT_SYMBOL} active_ctas={active}"
            );
            if crate::backend::diagnostics_enabled() {
                eprintln!(
                    "CONVROT_SM90_RESOURCE kernel={SM90_CONVROT_SYMBOL} regs={regs} local={local} static_smem={static_smem} dynamic_smem={SM90_CONVROT_SMEM_BYTES} active_ctas={active}"
                );
            }
            Some(f)
        } else {
            None
        };
        Ok(ConvrotFns {
            linear: module.load_function("convrot_linear")?,
            module,
            fwht_reg,
            fwht_smem,
            #[cfg(test)]
            fwht_probe,
            arch,
            striped,
            m_fast,
            n_fast_swizzled,
            m_fast_one_barrier,
            #[cfg(feature = "cuda")]
            sm90_wgmma,
            product,
            optin,
        })
    }

    pub fn launch_device(
        stream: &std::sync::Arc<crate::backend::gpu::CudaStream>,
        fns: &ConvrotFns,
        args: &ConvrotArgs,
    ) -> Result<()> {
        ensure!(
            args.rows > 0 && args.k > 0 && args.n > 0 && args.group > 0,
            "convrot launch extent"
        );
        let total = args
            .rows
            .checked_mul(args.n)
            .context("convrot output extent")?;
        if args.rows < i32::try_from(TENSOR_CORE_ROWS)? {
            ensure!(!args.fuse_silu, "fused ConvRot requires tensor-core rows");
            launch_rows(stream, &fns.linear, args, total)
        } else {
            launch_groups(stream, fns, args)
        }
    }

    fn launch_rows(
        stream: &std::sync::Arc<crate::backend::gpu::CudaStream>,
        function: &crate::backend::gpu::CudaFunction,
        args: &ConvrotArgs,
        total: i32,
    ) -> Result<()> {
        use crate::backend::gpu::{LaunchConfig, PushKernelArg};
        let threads = 128u32;
        unsafe {
            stream
                .launch_builder(function)
                .arg(&args.x)
                .arg(&args.qweight)
                .arg(&args.wscale)
                .arg(&args.y)
                .arg(&args.rows)
                .arg(&args.k)
                .arg(&args.n)
                .arg(&args.group)
                .launch(LaunchConfig {
                    grid_dim: ((total as u32).div_ceil(threads), 1, 1),
                    block_dim: (threads, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Resolves a `2..=4`-stage function slot from `slots`.
    fn staged_product_kernel<'a>(
        slots: &'a [Option<crate::backend::gpu::CudaFunction>; 3],
        stages: u8,
        kind: &str,
        arch: &crate::backend::setup::DeviceArchitecture,
    ) -> Result<&'a crate::backend::gpu::CudaFunction> {
        let idx = usize::from(stages.checked_sub(2).context("pipelined stage count")?);
        slots
            .get(idx)
            .and_then(|slot| slot.as_ref())
            .with_context(|| format!("{kind} product stages={stages} unavailable on {arch}"))
    }

    pub(crate) fn launch_product(
        stream: &std::sync::Arc<crate::backend::gpu::CudaStream>,
        fns: &ConvrotFns,
        args: &ConvrotArgs,
    ) -> Result<()> {
        use crate::backend::gpu::{LaunchConfig, PushKernelArg};
        ensure!(
            args.rows > 0 && args.n > 0 && args.k > 0 && args.k % 64 == 0,
            "convrot product shape"
        );
        let grid = args
            .product
            .grid(&fns.arch, args.rows as u32, args.n as u32);
        #[cfg(feature = "cuda")]
        if let Some(sm90) = fns.sm90_wgmma.as_ref() {
            let m_fast = match args.product {
                ProductKernel::NFast
                | ProductKernel::NFastLdsm
                | ProductKernel::NFastSwizzled { .. } => 0i32,
                ProductKernel::MFastLdsm { .. } => 1i32,
                ProductKernel::MFastStriped { tiles, stripes, .. } => {
                    let m = (args.rows as u32).div_ceil(args.product.tile_dims(&fns.arch).0);
                    ensure!(
                        fns.striped && tiles > 0 && tiles <= m && stripes == m.div_ceil(tiles),
                        "ConvRot striped product arch={} m_tiles={m} tiles={tiles} stripes={stripes}",
                        fns.arch
                    );
                    1i32
                }
            };
            let rows_u = usize::try_from(args.rows)?;
            let k_u = usize::try_from(args.k)?;
            let n_u = usize::try_from(args.n)?;
            let tmap_a = encode_tma_2d_u8(args.codes, k_u, rows_u, 128)?;
            let tmap_b = encode_tma_2d_u8(args.qweight, k_u, n_u, 256)?;
            unsafe {
                stream
                    .launch_builder(sm90)
                    .arg(&tmap_a)
                    .arg(&tmap_b)
                    .arg(&args.scales)
                    .arg(&args.wscale)
                    .arg(&args.y)
                    .arg(&args.rows)
                    .arg(&args.k)
                    .arg(&args.n)
                    .arg(&m_fast)
                    .launch(LaunchConfig {
                        grid_dim: grid,
                        block_dim: (384, 1, 1),
                        shared_mem_bytes: SM90_CONVROT_SMEM_BYTES,
                    })?;
            }
            return Ok(());
        }
        let product = match args.product {
            ProductKernel::NFast => &fns.product[0],
            ProductKernel::MFastLdsm { stages } => {
                staged_product_kernel(&fns.m_fast, stages, "M-fast", &fns.arch)?
            }
            ProductKernel::MFastStriped {
                tiles,
                stripes,
                one_barrier,
                stages,
            } => {
                let m = (args.rows as u32).div_ceil(args.product.tile_dims(&fns.arch).0);
                ensure!(
                    fns.striped && tiles > 0 && tiles <= m && stripes == m.div_ceil(tiles),
                    "ConvRot striped product arch={} m_tiles={m} tiles={tiles} stripes={stripes}",
                    fns.arch
                );
                if one_barrier {
                    fns.m_fast_one_barrier
                        .as_ref()
                        .context("one-barrier product requires sm120")?
                } else {
                    staged_product_kernel(&fns.m_fast, stages, "M-fast", &fns.arch)?
                }
            }
            ProductKernel::NFastLdsm => &fns.product[1],
            ProductKernel::NFastSwizzled { stages } => {
                staged_product_kernel(&fns.n_fast_swizzled, stages, "swizzled N-fast", &fns.arch)?
            }
        };
        unsafe {
            stream
                .launch_builder(product)
                .arg(&args.codes)
                .arg(&args.scales)
                .arg(&args.qweight)
                .arg(&args.wscale)
                .arg(&args.y)
                .arg(&args.rows)
                .arg(&args.k)
                .arg(&args.n)
                .launch(LaunchConfig {
                    grid_dim: grid,
                    block_dim: (args.product.threads(&fns.arch), 1, 1),
                    shared_mem_bytes: args.product.shared_mem_bytes(&fns.arch),
                })?;
        }
        Ok(())
    }

    /// Fused 1-pass Radix-4 FWHT + per-row INT8 quantize. The product is a separate launch.
    pub(crate) fn launch_rotate_quant(
        stream: &std::sync::Arc<crate::backend::gpu::CudaStream>,
        fns: &ConvrotFns,
        args: &ConvrotArgs,
    ) -> Result<()> {
        use crate::backend::gpu::{LaunchConfig, PushKernelArg};
        ensure!(
            args.rows > 0 && args.k > 0 && args.group > 0,
            "convrot FWHT extent"
        );
        let rows = u32::try_from(args.rows)?;
        let k = usize::try_from(args.k)?;
        let group = usize::try_from(args.group)?;
        ensure!(
            power_of_four(group) && k.is_multiple_of(group) && k.is_multiple_of(8),
            "convrot FWHT shape k={k} group={group}"
        );
        let plan = args.rotate.context("convrot FWHT plan missing")?;
        let silu = usize::from(args.fuse_silu);
        let (function, threads, shared_mem_bytes) = match plan {
            RotatePlan::Register {
                chunks_per_warp,
                threads,
            } => {
                ensure!(
                    group <= 256
                        && threads > 0
                        && threads.is_multiple_of(32)
                        && threads <= 1024
                        && k.div_ceil(256)
                            <= usize::from(chunks_per_warp) * (threads as usize / 32),
                    "convrot FWHT register plan {plan:?} invalid for k={k} group={group}"
                );
                let idx = match chunks_per_warp {
                    1 => 0,
                    2 => 1,
                    4 => 2,
                    _ => anyhow::bail!("convrot FWHT chunks_per_warp {chunks_per_warp}"),
                };
                (&fns.fwht_reg[silu][idx], threads, 0u32)
            }
            RotatePlan::Shared {
                threads,
                smem_bytes,
            } => {
                let need = u32::try_from(k.checked_mul(4).context("convrot FWHT smem")?)?;
                let avail = fwht_max_dynamic_smem(fns.optin)?;
                ensure!(
                    smem_bytes == need
                        && smem_bytes <= avail
                        && threads > 0
                        && threads.is_multiple_of(32)
                        && threads <= 1024,
                    "convrot FWHT shared plan {plan:?} invalid for k={k} avail={avail}"
                );
                (&fns.fwht_smem[silu], threads, smem_bytes)
            }
        };
        unsafe {
            stream
                .launch_builder(function)
                .arg(&args.x)
                .arg(&args.codes)
                .arg(&args.scales)
                .arg(&args.rows)
                .arg(&args.k)
                .arg(&args.group)
                .launch(LaunchConfig {
                    grid_dim: (rows, 1, 1),
                    block_dim: (threads, 1, 1),
                    shared_mem_bytes,
                })?;
        }
        Ok(())
    }

    fn launch_groups(
        stream: &std::sync::Arc<crate::backend::gpu::CudaStream>,
        fns: &ConvrotFns,
        args: &ConvrotArgs,
    ) -> Result<()> {
        launch_rotate_quant(stream, fns, args)?;
        launch_product(stream, fns, args)
    }
}

#[cfg(test)]
#[path = "convrot_tests.rs"]
mod tests;
