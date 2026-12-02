use super::cubin;
use crate::backend::gpu::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use crate::config::Config;
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::sync::Arc;

use crate::backend::gpu::{DevicePtr, DevicePtrMut};
use crate::backend::setup::{AttentionPlan, check_decode_attention_shape};

pub struct Attention {
    first: CudaFunction,
    second: CudaFunction,
    window_first: CudaFunction,
    sink_second: CudaFunction,
    scratch: CudaSlice<f32>,
    first_launch: LaunchConfig,
    second_launch: LaunchConfig,
    head_stride: i32,
    chunk: usize,
    capacity: i32,
    q_heads: i32,
    kv_heads: i32,
    plan: AttentionPlan,
}

pub struct GqaDecodeInput<'a, L: DevicePtr<i32> = CudaSlice<i32>> {
    pub q: &'a CudaSlice<bf16>,
    pub q_offset: usize,
    pub k: &'a CudaSlice<bf16>,
    pub v: &'a CudaSlice<bf16>,
    pub output: &'a mut CudaSlice<bf16>,
    pub output_offset: usize,
    pub length: &'a L,
    pub sinks: Option<&'a CudaSlice<bf16>>,
    pub window: Option<SlidingWindow<'a>>,
}

pub struct SlidingWindow<'a> {
    pub position: &'a CudaSlice<i32>,
    pub head_stride: i32,
}

pub(super) struct RingDecode {
    first: CudaFunction,
    merge: CudaFunction,
    first_launch: LaunchConfig,
    merge_launch: LaunchConfig,
    heads: u32,
    kv_heads: u32,
    ring: u32,
    chunk: u32,
    scale: f32,
}

pub(super) struct RingDecodeInput<'a> {
    pub q: super::contracts::Tensor<bf16, 3>,
    pub k: super::contracts::Tensor<bf16, 3>,
    pub v: super::contracts::Tensor<bf16, 3>,
    pub position: super::contracts::Tensor<i32, 1>,
    pub out: &'a mut super::contracts::TensorMut<bf16, 3>,
    pub lse: &'a mut super::contracts::TensorMut<f32, 1>,
    pub scratch: super::contracts::Scratch,
}

impl RingDecode {
    pub fn workspace(heads: usize, ring: usize) -> Result<usize> {
        ensure!(
            heads > 0 && heads.is_multiple_of(2) && ring >= 32 && ring.is_multiple_of(32),
            "invalid ring decode geometry"
        );
        heads
            .checked_mul(ring.div_ceil(32))
            .and_then(|n| n.checked_mul(258 * 4))
            .filter(|&n| n <= i32::MAX as usize)
            .context("ring decode workspace overflow")
    }

    pub fn new(
        ctx: &Arc<CudaContext>,
        heads: u32,
        kv_heads: u32,
        ring: u32,
        scale: f32,
    ) -> Result<Self> {
        Self::workspace(heads as usize, ring as usize)?;
        ensure!(
            kv_heads > 0
                && heads.is_multiple_of(kv_heads)
                && ring <= i32::MAX as u32 / 256
                && u64::from(kv_heads) * u64::from(ring) * 256 <= i32::MAX as u64,
            "invalid ring decode heads/stride"
        );
        ensure!(
            scale.is_finite() && scale > 0.0,
            "invalid ring decode scale"
        );
        #[cfg(feature = "cuda")]
        use cudarc::driver::sys::{CUdevice_attribute as A, CUfunction_attribute as F};
        let [max_x, max_y, _] = super::max_grid_dim(ctx)?;
        #[cfg(feature = "cuda")]
        let (sms, warp, shared_limit) = (
            ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
            ctx.attribute(A::CU_DEVICE_ATTRIBUTE_WARP_SIZE)?,
            ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)?,
        );
        #[cfg(feature = "rocm")]
        let (sms, warp, shared_limit) = (
            ctx.properties.compute_units,
            ctx.properties.warp,
            ctx.properties.shared_bytes,
        );
        ensure!(
            sms > 0 && warp == 32 && shared_limit > 0,
            "ring decode requires positive SM/CU count and 32-lane warps"
        );
        let sms = sms as usize;
        let module = cubin::module(ctx, "attention")?;
        let merge = module.load_function("flash_decode_ring_d256_merge")?;
        let mut selected = None;
        for pack in [1u32, 2, 4, 8] {
            if !(heads / kv_heads).is_multiple_of(pack) {
                continue;
            }
            let first = module.load_function(&format!("flash_decode_ring_d256_q{pack}"))?;
            let shared = pack * 4640;
            #[cfg(feature = "cuda")]
            let (regs, local, static_shared, threads) = (
                first.get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)?,
                first.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?,
                first.get_attribute(F::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?,
                first.get_attribute(F::CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?,
            );
            #[cfg(feature = "rocm")]
            let (regs, local, static_shared, threads) = (
                first.registers_per_thread()?,
                first.local_size_bytes()?,
                first.shared_size_bytes()?,
                first.max_threads_per_block()?,
            );
            ensure!(
                regs > 0
                    && regs <= 255
                    && local == 0
                    && threads >= 128
                    && shared as i32 + static_shared <= shared_limit,
                "ring decode resource limit pack={pack} regs={regs} local={local} shared={shared}+{static_shared}"
            );
            let resident =
                first.occupancy_max_active_blocks_per_multiprocessor(128, shared as usize, None)?
                    as usize;
            ensure!(resident > 0, "ring decode zero occupancy pack={pack}");
            let slots = sms
                .checked_mul(resident)
                .context("ring decode occupancy overflow")?;
            if crate::backend::diagnostics_enabled() {
                eprintln!(
                    "{}",
                    serde_json::json!({"ring_decode_resources":{
                        "pack":pack,"sms":sms,"registers":regs,"local_bytes":local,
                        "static_shared_bytes":static_shared,"dynamic_shared_bytes":shared,"resident_blocks":resident
                    }})
                );
            }
            for chunk in (32..=ring).step_by(32) {
                let parts = ring.div_ceil(chunk);
                let blocks = (heads / pack) as usize * parts as usize;
                ensure!(
                    parts <= max_x && heads / pack <= max_y,
                    "ring decode grid exceeds device bounds"
                );
                let score = (
                    blocks.min(sms),
                    blocks.min(slots) as f64 / slots as f64,
                    pack,
                    std::cmp::Reverse(parts),
                );
                if selected.as_ref().is_none_or(|(best, _)| score > *best) {
                    selected = Some((
                        score,
                        Self {
                            first: first.clone(),
                            merge: merge.clone(),
                            first_launch: LaunchConfig {
                                grid_dim: (parts, heads / pack, 1),
                                block_dim: (128, 1, 1),
                                shared_mem_bytes: shared,
                            },
                            merge_launch: LaunchConfig {
                                grid_dim: (heads, 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: (2 * parts + 256) * 4,
                            },
                            heads,
                            kv_heads,
                            ring,
                            chunk,
                            scale,
                        },
                    ));
                }
            }
        }
        let (score, plan) = selected.context("ring decode has no head pack")?;
        #[cfg(feature = "cuda")]
        let (regs, local, shared, threads) = (
            merge.get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)?,
            merge.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?,
            merge.get_attribute(F::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?,
            merge.get_attribute(F::CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?,
        );
        #[cfg(feature = "rocm")]
        let (regs, local, shared, threads) = (
            merge.registers_per_thread()?,
            merge.local_size_bytes()?,
            merge.shared_size_bytes()?,
            merge.max_threads_per_block()?,
        );
        ensure!(
            regs > 0
                && regs <= 255
                && local == 0
                && threads >= 256
                && shared + plan.merge_launch.shared_mem_bytes as i32 <= shared_limit,
            "ring decode merge resource limit"
        );
        let merge_resident = merge.occupancy_max_active_blocks_per_multiprocessor(
            256,
            plan.merge_launch.shared_mem_bytes as usize,
            None,
        )?;
        ensure!(merge_resident > 0, "ring decode merge zero occupancy");
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"ring_decode_plan":{
                    "head_dim":256,"heads":heads,"kv_heads":kv_heads,"ring":ring,"scale":scale,
                    "pack":score.2,"chunk":plan.chunk,"parts":plan.first_launch.grid_dim.0,
                    "blocks":plan.first_launch.grid_dim.0 * plan.first_launch.grid_dim.1,
                    "sms":sms,"resident_fraction":score.1,"workspace_bytes":plan.workspace_bytes(),
                    "merge_registers":regs,"merge_local_bytes":local,"merge_static_shared_bytes":shared,
                    "merge_dynamic_shared_bytes":plan.merge_launch.shared_mem_bytes,"merge_resident_blocks":merge_resident
                }})
            );
        }
        Ok(plan)
    }

    fn workspace_bytes(&self) -> u64 {
        u64::from(self.heads) * u64::from(self.first_launch.grid_dim.0) * 258 * 4
    }

    pub fn run(&self, stream: &Arc<CudaStream>, b: RingDecodeInput<'_>) -> Result<()> {
        use super::contracts::no_overlap;
        for t in [b.q, b.k, b.v, b.out.0] {
            t.validate()?;
        }
        b.position.validate()?;
        b.lse.0.validate()?;
        ensure!(
            b.q.shape == [1, self.heads, 256]
                && b.out.0.shape == b.q.shape
                && b.q.stride[1..] == [256, 1]
                && b.out.0.stride[1..] == [256, 1],
            "ring decode Q/output shape"
        );
        for t in [b.k, b.v] {
            ensure!(
                t.shape == [self.kv_heads, self.ring, 256]
                    && t.stride == [u64::from(self.ring) * 256, 256, 1],
                "ring decode KV shape"
            );
        }
        ensure!(
            b.position.shape == [1] && b.lse.0.shape == [self.heads] && b.lse.0.stride == [1],
            "ring decode position/LSE shape"
        );
        b.scratch.validate(self.workspace_bytes())?;
        for t in [b.q, b.k, b.v] {
            ensure!(
                t.ptr.is_multiple_of(16),
                "ring decode vector input alignment"
            );
            no_overlap(&t, &b.out.0, "ring input", "output")?;
            no_overlap(&t, &b.lse.0, "ring input", "LSE")?;
        }
        no_overlap(&b.out.0, &b.lse.0, "output", "LSE")?;
        no_overlap(&b.position, &b.out.0, "position", "output")?;
        no_overlap(&b.position, &b.lse.0, "position", "LSE")?;
        let spans = [
            (b.q.ptr, b.q.span_bytes),
            (b.k.ptr, b.k.span_bytes),
            (b.v.ptr, b.v.span_bytes),
            (b.position.ptr, b.position.span_bytes),
            (b.out.0.ptr, b.out.0.span_bytes),
            (b.lse.0.ptr, b.lse.0.span_bytes),
        ];
        ensure!(
            spans
                .iter()
                .all(|&(ptr, bytes)| ptr + bytes <= b.scratch.ptr
                    || b.scratch.ptr + b.scratch.bytes <= ptr),
            "ring decode scratch aliases live tensors"
        );
        unsafe {
            stream
                .launch_builder(&self.first)
                .arg(&b.q.ptr)
                .arg(&b.k.ptr)
                .arg(&b.v.ptr)
                .arg(&b.scratch.ptr)
                .arg(&b.position.ptr)
                .arg(&self.heads)
                .arg(&self.kv_heads)
                .arg(&self.ring)
                .arg(&self.chunk)
                .arg(&self.scale)
                .launch(self.first_launch)?;
            stream
                .launch_builder(&self.merge)
                .arg(&b.scratch.ptr)
                .arg(&b.out.0.ptr)
                .arg(&b.lse.0.ptr)
                .arg(&b.position.ptr)
                .arg(&self.heads)
                .arg(&self.ring)
                .arg(&self.chunk)
                .launch(self.merge_launch)?;
        }
        Ok(())
    }
}

pub(super) struct CausalDecodeD512 {
    first: CudaFunction,
    merge: CudaFunction,
    first_launch: LaunchConfig,
    merge_launch: LaunchConfig,
    heads: u32,
    kv_heads: u32,
    capacity: u32,
    chunk: u32,
    scale: f32,
}

pub(super) struct CausalDecodeD512Input<'a> {
    pub q: super::contracts::Tensor<bf16, 3>,
    pub k: super::contracts::Tensor<bf16, 3>,
    pub v: super::contracts::Tensor<bf16, 3>,
    pub position: super::contracts::Tensor<i32, 1>,
    pub out: &'a mut super::contracts::TensorMut<bf16, 3>,
    pub lse: &'a mut super::contracts::TensorMut<f32, 1>,
    pub scratch: super::contracts::Scratch,
}

impl CausalDecodeD512 {
    pub fn workspace(heads: usize, capacity: usize) -> Result<usize> {
        ensure!(
            heads > 0 && heads.is_multiple_of(2) && capacity >= 32,
            "invalid causal decode d512 geometry"
        );
        heads
            .checked_mul(capacity.div_ceil(32))
            .and_then(|n| n.checked_mul(514 * 4))
            .filter(|&n| n <= i32::MAX as usize)
            .context("causal decode d512 workspace overflow")
    }

    pub(super) fn select_partition_chunk(
        heads: u32,
        kv_heads: u32,
        capacity: u32,
        sms: usize,
        merge_shared_room: usize,
        max_grid: (u32, u32),
        residents: &[(u32, usize)],
    ) -> Result<(u32, u32, u32, usize)> {
        ensure!(
            heads > 0
                && kv_heads > 0
                && heads.is_multiple_of(kv_heads)
                && capacity >= 32
                && sms > 0,
            "invalid causal decode d512 selection parameters"
        );
        // Reference context of the setup ranking.
        let ref_len = capacity.min(1024);
        let mut selected = None;
        for &(pack, resident) in residents {
            if !(heads / kv_heads).is_multiple_of(pack) || resident == 0 {
                continue;
            }
            let slots = sms
                .checked_mul(resident)
                .context("causal decode d512 occupancy overflow")?;
            for chunk in (32..=capacity).step_by(32) {
                let max_parts = capacity.div_ceil(chunk);
                let merge_shared = (2 * max_parts as usize + 512) * 4;
                if merge_shared > merge_shared_room {
                    continue;
                }
                ensure!(
                    max_parts <= max_grid.0 && heads / pack <= max_grid.1,
                    "causal decode d512 grid exceeds device bounds"
                );
                let ref_parts = ref_len.div_ceil(chunk);
                let ref_blocks = (heads / pack) as usize * ref_parts as usize;
                let fill_permille = (ref_blocks.min(slots) * 1024) / slots;
                let score = (
                    ref_blocks.min(sms),
                    pack,
                    fill_permille,
                    std::cmp::Reverse(ref_parts),
                    chunk,
                );
                if selected
                    .as_ref()
                    .is_none_or(|(best, _, _, _, _)| score > *best)
                {
                    selected = Some((score, pack, chunk, max_parts, fill_permille));
                }
            }
        }
        let (_, pack, chunk, max_parts, fill_permille) =
            selected.context("causal decode d512 has no valid (pack, chunk) plan")?;
        Ok((pack, chunk, max_parts, fill_permille))
    }

    pub fn new(
        ctx: &Arc<CudaContext>,
        heads: u32,
        kv_heads: u32,
        capacity: u32,
        scale: f32,
    ) -> Result<Self> {
        Self::workspace(heads as usize, capacity as usize)?;
        ensure!(
            kv_heads > 0
                && heads.is_multiple_of(kv_heads)
                && capacity <= i32::MAX as u32 / 512
                && u64::from(kv_heads) * u64::from(capacity) * 512 <= i32::MAX as u64,
            "invalid causal decode d512 heads/stride"
        );
        ensure!(
            scale.is_finite() && scale > 0.0,
            "invalid causal decode d512 scale"
        );
        #[cfg(feature = "cuda")]
        use cudarc::driver::sys::{CUdevice_attribute as A, CUfunction_attribute as F};
        let [max_x, max_y, _] = super::max_grid_dim(ctx)?;
        #[cfg(feature = "cuda")]
        let (sms, warp, shared_limit) = (
            ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
            ctx.attribute(A::CU_DEVICE_ATTRIBUTE_WARP_SIZE)?,
            ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)?,
        );
        #[cfg(feature = "rocm")]
        let (sms, warp, shared_limit) = (
            ctx.properties.compute_units,
            ctx.properties.warp,
            ctx.properties.shared_bytes,
        );
        ensure!(
            sms > 0 && warp == 32 && shared_limit > 0,
            "causal decode d512 requires positive SM/CU count and 32-lane warps"
        );
        let sms = sms as usize;
        let module = cubin::module(ctx, "attention")?;
        let merge = module.load_function("flash_decode_d512_merge")?;
        #[cfg(feature = "cuda")]
        let (merge_regs, merge_local, merge_static_shared, merge_threads) = (
            merge.get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)?,
            merge.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?,
            merge.get_attribute(F::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?,
            merge.get_attribute(F::CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?,
        );
        #[cfg(feature = "rocm")]
        let (merge_regs, merge_local, merge_static_shared, merge_threads) = (
            merge.registers_per_thread()?,
            merge.local_size_bytes()?,
            merge.shared_size_bytes()?,
            merge.max_threads_per_block()?,
        );
        ensure!(
            merge_regs > 0
                && merge_regs <= 255
                && merge_local == 0
                && merge_threads >= 512
                && merge_static_shared >= 0
                && merge_static_shared < shared_limit,
            "causal decode d512 merge resource limit"
        );
        let merge_shared_room = (shared_limit - merge_static_shared) as usize;
        let mut residents = Vec::with_capacity(3);
        let mut functions = Vec::with_capacity(3);
        for pack in [1u32, 2, 4] {
            if !(heads / kv_heads).is_multiple_of(pack) {
                continue;
            }
            let first = module.load_function(&format!("flash_decode_d512_q{pack}"))?;
            let shared = pack * 9248;
            #[cfg(feature = "cuda")]
            let (regs, local, static_shared, threads) = (
                first.get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)?,
                first.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?,
                first.get_attribute(F::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?,
                first.get_attribute(F::CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?,
            );
            #[cfg(feature = "rocm")]
            let (regs, local, static_shared, threads) = (
                first.registers_per_thread()?,
                first.local_size_bytes()?,
                first.shared_size_bytes()?,
                first.max_threads_per_block()?,
            );
            ensure!(
                regs > 0
                    && regs <= 255
                    && local == 0
                    && threads >= 128
                    && shared as i32 + static_shared <= shared_limit,
                "causal decode d512 resource limit pack={pack} regs={regs} local={local} shared={shared}+{static_shared}"
            );
            let resident =
                first.occupancy_max_active_blocks_per_multiprocessor(128, shared as usize, None)?
                    as usize;
            ensure!(
                resident > 0,
                "causal decode d512 zero occupancy pack={pack}"
            );
            if crate::backend::diagnostics_enabled() {
                eprintln!(
                    "{}",
                    serde_json::json!({"causal_decode_d512_resources":{
                        "pack":pack,"sms":sms,"registers":regs,"local_bytes":local,
                        "static_shared_bytes":static_shared,"dynamic_shared_bytes":shared,"resident_blocks":resident
                    }})
                );
            }
            residents.push((pack, resident));
            functions.push((pack, first));
        }
        let (pack, chunk, max_parts, fill_permille) = Self::select_partition_chunk(
            heads,
            kv_heads,
            capacity,
            sms,
            merge_shared_room,
            (max_x, max_y),
            &residents,
        )?;
        let first = functions
            .into_iter()
            .find_map(|(p, f)| (p == pack).then_some(f))
            .context("causal decode d512 selected function missing")?;
        let plan = Self {
            first,
            merge: merge.clone(),
            first_launch: LaunchConfig {
                grid_dim: (max_parts, heads / pack, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: pack * 9248,
            },
            merge_launch: LaunchConfig {
                grid_dim: (heads, 1, 1),
                block_dim: (512, 1, 1),
                shared_mem_bytes: (2 * max_parts + 512) * 4,
            },
            heads,
            kv_heads,
            capacity,
            chunk,
            scale,
        };
        let merge_resident = merge.occupancy_max_active_blocks_per_multiprocessor(
            512,
            plan.merge_launch.shared_mem_bytes as usize,
            None,
        )?;
        ensure!(
            merge_resident > 0,
            "causal decode d512 merge zero occupancy"
        );
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"causal_decode_d512_plan":{
                    "head_dim":512,"heads":heads,"kv_heads":kv_heads,"capacity":capacity,"scale":scale,
                    "pack":pack,"chunk":plan.chunk,"max_parts":plan.first_launch.grid_dim.0,
                    "max_blocks":plan.first_launch.grid_dim.0 * plan.first_launch.grid_dim.1,
                    "sms":sms,"resident_fill_permille":fill_permille,"workspace_bytes":plan.workspace_bytes(),
                    "merge_registers":merge_regs,"merge_local_bytes":merge_local,"merge_static_shared_bytes":merge_static_shared,
                    "merge_dynamic_shared_bytes":plan.merge_launch.shared_mem_bytes,"merge_resident_blocks":merge_resident
                }})
            );
        }
        Ok(plan)
    }

    pub fn workspace_bytes(&self) -> u64 {
        u64::from(self.heads) * u64::from(self.first_launch.grid_dim.0) * 514 * 4
    }

    pub fn run(&self, stream: &Arc<CudaStream>, b: CausalDecodeD512Input<'_>) -> Result<()> {
        use super::contracts::no_overlap;
        for t in [b.q, b.k, b.v, b.out.0] {
            t.validate()?;
        }
        b.position.validate()?;
        b.lse.0.validate()?;
        ensure!(
            b.q.shape == [1, self.heads, 512]
                && b.out.0.shape == b.q.shape
                && b.q.stride[1..] == [512, 1]
                && b.out.0.stride[1..] == [512, 1],
            "causal decode d512 Q/output shape"
        );
        for t in [b.k, b.v] {
            ensure!(
                t.shape == [self.kv_heads, self.capacity, 512]
                    && t.stride == [u64::from(self.capacity) * 512, 512, 1],
                "causal decode d512 KV shape"
            );
        }
        ensure!(
            b.position.shape == [1] && b.lse.0.shape == [self.heads] && b.lse.0.stride == [1],
            "causal decode d512 position/LSE shape"
        );
        b.scratch.validate(self.workspace_bytes())?;
        for t in [b.q, b.k, b.v] {
            ensure!(
                t.ptr.is_multiple_of(16),
                "causal decode d512 vector input alignment"
            );
            no_overlap(&t, &b.out.0, "causal d512 input", "output")?;
            no_overlap(&t, &b.lse.0, "causal d512 input", "LSE")?;
        }
        no_overlap(&b.q, &b.k, "Q", "K")?;
        no_overlap(&b.q, &b.v, "Q", "V")?;
        no_overlap(&b.k, &b.v, "K", "V")?;
        no_overlap(&b.out.0, &b.lse.0, "output", "LSE")?;
        no_overlap(&b.position, &b.out.0, "position", "output")?;
        no_overlap(&b.position, &b.lse.0, "position", "LSE")?;
        let spans = [
            (b.q.ptr, b.q.span_bytes),
            (b.k.ptr, b.k.span_bytes),
            (b.v.ptr, b.v.span_bytes),
            (b.position.ptr, b.position.span_bytes),
            (b.out.0.ptr, b.out.0.span_bytes),
            (b.lse.0.ptr, b.lse.0.span_bytes),
        ];
        ensure!(
            spans
                .iter()
                .all(|&(ptr, bytes)| ptr + bytes <= b.scratch.ptr
                    || b.scratch.ptr + b.scratch.bytes <= ptr),
            "causal decode d512 scratch aliases live tensors"
        );
        unsafe {
            stream
                .launch_builder(&self.first)
                .arg(&b.q.ptr)
                .arg(&b.k.ptr)
                .arg(&b.v.ptr)
                .arg(&b.scratch.ptr)
                .arg(&b.position.ptr)
                .arg(&self.heads)
                .arg(&self.kv_heads)
                .arg(&self.capacity)
                .arg(&self.chunk)
                .arg(&self.scale)
                .launch(self.first_launch)?;
            stream
                .launch_builder(&self.merge)
                .arg(&b.scratch.ptr)
                .arg(&b.out.0.ptr)
                .arg(&b.lse.0.ptr)
                .arg(&b.position.ptr)
                .arg(&self.heads)
                .arg(&self.capacity)
                .arg(&self.chunk)
                .launch(self.merge_launch)?;
        }
        Ok(())
    }
}

fn decode_row_span(
    label: &str,
    elements: usize,
    offset: usize,
    width: usize,
) -> Result<std::ops::Range<usize>> {
    let end = offset
        .checked_add(width)
        .with_context(|| format!("D128 {label} row end overflows"))?;
    ensure!(
        end <= elements,
        "D128 {label} row {offset}..{end} exceeds {elements} elements"
    );
    Ok(offset..end)
}

fn decode_kv_length(value: i32, capacity: i32) -> Result<u32> {
    ensure!(
        (1..=capacity).contains(&value),
        "D128 KV length {value} outside 1..={capacity}"
    );
    Ok(value as u32)
}

#[test]
fn d128_exact_length_and_offsets() -> Result<()> {
    for n in [128, 129] {
        assert_eq!(decode_kv_length(n, 129)?, n as u32);
    }
    for n in [-1, 0, 130, 256] {
        assert!(decode_kv_length(n, 129).is_err());
    }
    let width = 32 * 128;
    assert_eq!(decode_row_span("Q", width + 8, 8, width)?, 8..width + 8);
    for (elements, offset) in [
        (width - 1, 0),
        (width + 8, 9),
        (width, width + 1),
        (width, usize::MAX),
    ] {
        assert!(decode_row_span("output", elements, offset, width).is_err());
    }
    Ok(())
}

impl Attention {
    pub fn phase1_blocks_per_sm(&self) -> Result<usize> {
        Ok(self.first.occupancy_max_active_blocks_per_multiprocessor(
            self.first_launch.block_dim.0,
            self.first_launch.shared_mem_bytes as usize,
            None,
        )? as usize)
    }

    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        c: &Config,
        capacity: usize,
        settings: AttentionPlan,
    ) -> Result<Self> {
        Self::candidate(ctx, stream, c, capacity, settings, true)
    }

    pub fn candidate(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        c: &Config,
        capacity: usize,
        settings: AttentionPlan,
        log: bool,
    ) -> Result<Self> {
        check_decode_attention_shape(c, settings.qpack)?;
        let chunk = settings.chunk;
        ensure!(
            (1..=i32::MAX as usize / 128).contains(&capacity),
            "D128 attention capacity {capacity} is outside the positive KV stride range"
        );
        ensure!(
            chunk > 0 && chunk <= i32::MAX as usize - capacity,
            "attention chunk and cache length must fit a positive int"
        );
        ensure!(
            settings.threads >= 32
                && settings.threads <= 1024
                && settings.threads.is_multiple_of(32),
            "attention threads must be a multiple of 32 in 32..=1024"
        );
        ensure!(
            settings.merge_threads >= 128
                && settings.merge_threads <= 1024
                && settings.merge_threads.is_power_of_two(),
            "attention merge threads must be a power of two in 128..=1024"
        );
        let chunks = capacity.div_ceil(chunk);
        let first_smem = settings.qpack * (settings.threads as usize / 32) * 130 * 4;
        let second_smem = (2 * chunks + settings.merge_threads as usize) * 4;
        ensure!(
            first_smem <= 48 * 1024 && second_smem <= 48 * 1024,
            "decode attention shared memory exceeds 48 KiB: phase1={first_smem}, phase2={second_smem}"
        );
        let module = cubin::module(ctx, "attention")?;
        let first = module.load_function(&format!("flash_decode_phase1_q{}", settings.qpack))?;
        let second = module.load_function("flash_decode_phase2")?;
        let window_first =
            module.load_function(&format!("flash_decode_window_phase1_q{}", settings.qpack))?;
        let sink_second = module.load_function("flash_decode_sink_phase2")?;
        ensure!(
            settings.threads as i32 <= first.max_threads_per_block()?
                && settings.merge_threads as i32 <= second.max_threads_per_block()?
                && settings.threads as i32 <= window_first.max_threads_per_block()?
                && settings.merge_threads as i32 <= sink_second.max_threads_per_block()?,
            "decode attention block size exceeds kernel limit"
        );
        let scratch = stream.alloc_zeros(c.num_attention_heads * chunks * 130)?;
        let first_launch = LaunchConfig {
            grid_dim: (
                chunks as u32,
                (c.num_attention_heads / settings.qpack) as u32,
                1,
            ),
            block_dim: (settings.threads, 1, 1),
            shared_mem_bytes: first_smem as u32,
        };
        let second_launch = LaunchConfig {
            grid_dim: (c.num_attention_heads as u32, 1, 1),
            block_dim: (settings.merge_threads, 1, 1),
            shared_mem_bytes: second_smem as u32,
        };
        if log {
            eprintln!(
                "{}",
                serde_json::json!({"decode_attention_plan":{
            "settings":settings,"selected_chunk":chunk,"max_chunks":chunks,
            "scratch_bytes":c.num_attention_heads*chunks*130*4,
            "phase1_smem_bytes":first_smem,"phase2_smem_bytes":second_smem,
            "length":"device scalar counts KV positions including current token"}})
            );
        }
        Ok(Self {
            first,
            second,
            window_first,
            sink_second,
            scratch,
            first_launch,
            second_launch,
            head_stride: (capacity * 128) as i32,
            chunk,
            capacity: capacity as i32,
            q_heads: c.num_attention_heads as i32,
            kv_heads: c.num_key_value_heads as i32,
            plan: settings,
        })
    }

    pub fn run(
        &mut self,
        stream: &Arc<CudaStream>,
        qkv: &CudaSlice<bf16>,
        k: &CudaSlice<bf16>,
        v: &CudaSlice<bf16>,
        output: &mut CudaSlice<bf16>,
        length: &CudaSlice<i32>,
    ) -> Result<()> {
        self.run_with(
            stream,
            GqaDecodeInput {
                q: qkv,
                q_offset: 0,
                k,
                v,
                output,
                output_offset: 0,
                length,
                sinks: None,
                window: None,
            },
        )
    }

    pub fn run_with<L: DevicePtr<i32>>(
        &mut self,
        stream: &Arc<CudaStream>,
        input: GqaDecodeInput<'_, L>,
    ) -> Result<()> {
        ensure!(
            input
                .sinks
                .is_none_or(|sinks| sinks.len() >= self.q_heads as usize),
            "decode attention sink table does not cover the query heads"
        );
        let GqaDecodeInput {
            q,
            q_offset,
            k,
            v,
            output,
            output_offset,
            length,
            sinks,
            window,
        } = input;
        let chunk = self.chunk as i32;
        let gqa = self.q_heads / self.kv_heads;
        let width = self.q_heads as usize * 128;
        let q_span = decode_row_span("Q", q.len(), q_offset, width)?;
        let output_span = decode_row_span("output", output.len(), output_offset, width)?;
        ensure!(!length.is_empty(), "D128 KV length buffer is empty");
        let q = q.slice(q_span);
        let mut output = output.slice_mut(output_span);
        let (len_ptr, _len_guard) = length.device_ptr(stream);
        unsafe {
            if let Some(window) = window {
                stream
                    .launch_builder(&self.window_first)
                    .arg(&q)
                    .arg(k)
                    .arg(v)
                    .arg(&mut self.scratch)
                    .arg(&len_ptr)
                    .arg(&self.q_heads)
                    .arg(&self.kv_heads)
                    .arg(&gqa)
                    .arg(&128i32)
                    .arg(&window.head_stride)
                    .arg(&128i32)
                    .arg(&window.head_stride)
                    .arg(&128i32)
                    .arg(&chunk)
                    .arg(window.position)
                    .arg(&(window.head_stride / 128))
                    .launch(self.first_launch)?;
            } else {
                stream
                    .launch_builder(&self.first)
                    .arg(&q)
                    .arg(k)
                    .arg(v)
                    .arg(&mut self.scratch)
                    .arg(&len_ptr)
                    .arg(&self.q_heads)
                    .arg(&self.kv_heads)
                    .arg(&gqa)
                    .arg(&128i32)
                    .arg(&self.head_stride)
                    .arg(&128i32)
                    .arg(&self.head_stride)
                    .arg(&128i32)
                    .arg(&chunk)
                    .launch(self.first_launch)?;
            }
            if let Some(sinks) = sinks {
                stream
                    .launch_builder(&self.sink_second)
                    .arg(&mut self.scratch)
                    .arg(&mut output)
                    .arg(sinks)
                    .arg(&len_ptr)
                    .arg(&self.q_heads)
                    .arg(&self.kv_heads)
                    .arg(&gqa)
                    .arg(&128i32)
                    .arg(&chunk)
                    .launch(self.second_launch)?;
            } else {
                stream
                    .launch_builder(&self.second)
                    .arg(&mut self.scratch)
                    .arg(&mut output)
                    .arg(&len_ptr)
                    .arg(&self.q_heads)
                    .arg(&self.kv_heads)
                    .arg(&gqa)
                    .arg(&128i32)
                    .arg(&chunk)
                    .launch(self.second_launch)?;
            }
        }
        Ok(())
    }

    pub fn set_length(
        &self,
        stream: &Arc<CudaStream>,
        value: i32,
        length: &mut CudaSlice<i32>,
    ) -> Result<()> {
        let bits = decode_kv_length(value, self.capacity)?;
        ensure!(!length.is_empty(), "D128 KV length buffer is empty");
        let (ptr, _length) = length.device_ptr_mut(stream);
        stream.context().bind_to_thread()?;
        unsafe {
            #[cfg(feature = "cuda")]
            cudarc::driver::sys::cuMemsetD32Async(ptr, bits, 1, stream.cu_stream()).result()?;
            #[cfg(feature = "rocm")]
            stream.memset_words(ptr, bits, 1)?;
        }
        Ok(())
    }

    pub fn chunk(&self) -> usize {
        self.chunk
    }

    pub fn plan(&self) -> AttentionPlan {
        self.plan
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use crate::backend::gpu::CudaModule;
    use half::f16;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Shape {
        Full,
        Window,
        Sink,
        Ring256,
        Causal512,
        Packed,
    }

    #[derive(Clone, Copy)]
    enum Words {
        Half,
        Bfloat,
    }
    impl Words {
        fn encode(self, x: f32) -> u16 {
            match self {
                Self::Half => f16::from_f32(x).to_bits(),
                Self::Bfloat => bf16::from_f32(x).to_bits(),
            }
        }
        fn read(self, x: u16) -> f32 {
            match self {
                Self::Half => f16::from_bits(x).to_f32(),
                Self::Bfloat => bf16::from_bits(x).to_f32(),
            }
        }
    }

    fn check_decode_words(
        stream: &Arc<CudaStream>,
        module: &Arc<CudaModule>,
        shape: Shape,
        words: Words,
        weighted: bool,
        pack: i32,
    ) -> Result<()> {
        let width = match shape {
            Shape::Ring256 => 256,
            Shape::Causal512 => 512,
            _ => 128,
        };
        let (slots, logical): (usize, &[usize]) = match shape {
            Shape::Window => (3, &[2, 0]),
            Shape::Ring256 => (2, &[1, 0]),
            Shape::Packed => (3, &[0, 1, 2]),
            _ => (3, &[0, 1]),
        };
        let rows = if shape == Shape::Packed { 2 } else { 1 };
        let heads = 2;
        let stride = (heads + usize::from(shape == Shape::Packed)) * width;
        let scale = 1.0 / (width as f32).sqrt();
        let value = |p: usize, d: usize| [1., 3., -2.][p] + (d % 7) as f32 * 0.125;
        let query = |r: usize, h: usize| {
            if weighted {
                if (r + h).is_multiple_of(2) { 4. } else { -4. }
            } else {
                0.
            }
        };
        let mut q = vec![0u16; rows * stride];
        let mut k = vec![words.encode(-4.); slots * width];
        let mut v = vec![words.encode(-31.); slots * width];
        for r in 0..rows {
            for h in 0..heads {
                q[r * stride + h * width + 17] = words.encode(query(r, h));
            }
        }
        for (p, &slot) in logical.iter().enumerate() {
            k[slot * width..(slot + 1) * width].fill(0);
            k[slot * width + 17] = words.encode(p as f32);
            for d in 0..width {
                v[slot * width + d] = words.encode(value(p, d));
            }
        }
        let q = stream.clone_htod(&q)?;
        let k = stream.clone_htod(&k)?;
        let v = stream.clone_htod(&v)?;
        let position = stream.clone_htod(&[match shape {
            Shape::Window => 3,
            Shape::Ring256 => 2,
            _ => 1i32,
        }])?;
        let len = stream.clone_htod(&[if shape == Shape::Packed { 1i32 } else { 2 }])?;
        let sinks = stream.clone_htod(&[bf16::ONE, bf16::from_f32(-0.5)])?;
        let mut lse = stream.alloc_zeros::<f32>(heads * rows)?;
        let parts = logical.len();
        let mut scratch = stream.alloc_zeros::<f32>(rows * heads * parts * (width + 2))?;
        let mut out = stream.clone_htod(&vec![0x5555u16; rows * stride])?;
        let hi = heads as i32;
        let dh = width as i32;
        let kv_stride = (slots * width) as i32;
        let token_stride = stride as i32;
        let count = rows as i32;
        let cap = slots as i32;
        let config = |grid, block, shared| LaunchConfig {
            grid_dim: grid,
            block_dim: (block, 1, 1),
            shared_mem_bytes: shared,
        };
        let suffix = match shape {
            Shape::Window => "window_phase1",
            Shape::Ring256 => "ring_d256",
            Shape::Causal512 => "d512",
            Shape::Packed => "mq_phase1",
            _ => "phase1",
        };
        let first = module.load_function(&format!("flash_decode_{suffix}_q{pack}"))?;
        let second = module.load_function(match shape {
            Shape::Ring256 => "flash_decode_ring_d256_merge",
            Shape::Causal512 => "flash_decode_d512_merge",
            Shape::Sink => "flash_decode_sink_phase2",
            Shape::Packed => "flash_decode_mq_phase2",
            _ => "flash_decode_phase2",
        })?;
        let phase1_bytes = pack as u32
            * match width {
                256 => 4640,
                512 => 9248,
                _ => 4 * 130 * 4,
            };
        let first_cfg = config(
            (parts as u32, hi as u32 / pack as u32, rows as u32),
            128,
            phase1_bytes,
        );
        let merge_cfg = config(
            ((rows * heads) as u32, 1, 1),
            width as u32,
            ((2 * parts + width) * 4) as u32,
        );
        unsafe {
            let mut args = stream.launch_builder(&first);
            args.arg(&q).arg(&k).arg(&v).arg(&mut scratch);
            match shape {
                Shape::Ring256 | Shape::Causal512 => {
                    args.arg(&position)
                        .arg(&hi)
                        .arg(&1i32)
                        .arg(&cap)
                        .arg(&1i32)
                        .arg(&scale);
                }
                Shape::Packed => {
                    args.arg(&len)
                        .arg(&count)
                        .arg(&hi)
                        .arg(&1i32)
                        .arg(&hi)
                        .arg(&dh)
                        .arg(&token_stride)
                        .arg(&dh)
                        .arg(&kv_stride)
                        .arg(&dh)
                        .arg(&kv_stride)
                        .arg(&dh)
                        .arg(&1i32);
                }
                _ => {
                    args.arg(&len)
                        .arg(&hi)
                        .arg(&1i32)
                        .arg(&hi)
                        .arg(&dh)
                        .arg(&kv_stride)
                        .arg(&dh)
                        .arg(&kv_stride)
                        .arg(&dh)
                        .arg(&1i32);
                    if shape == Shape::Window {
                        args.arg(&position).arg(&cap);
                    }
                }
            }
            args.launch(first_cfg)?;
            let mut args = stream.launch_builder(&second);
            args.arg(&scratch).arg(&mut out);
            match shape {
                Shape::Ring256 | Shape::Causal512 => {
                    args.arg(&mut lse)
                        .arg(&position)
                        .arg(&hi)
                        .arg(&cap)
                        .arg(&1i32);
                }
                Shape::Packed => {
                    args.arg(&len)
                        .arg(&count)
                        .arg(&hi)
                        .arg(&1i32)
                        .arg(&hi)
                        .arg(&dh)
                        .arg(&token_stride)
                        .arg(&dh)
                        .arg(&1i32);
                }
                _ => {
                    if shape == Shape::Sink {
                        args.arg(&sinks);
                    }
                    args.arg(&len)
                        .arg(&hi)
                        .arg(&1i32)
                        .arg(&hi)
                        .arg(&dh)
                        .arg(&1i32);
                }
            }
            args.launch(merge_cfg)?;
        }
        let got = stream.clone_dtoh(&out)?;
        let partial = stream.clone_dtoh(&scratch)?;
        let lse_host = stream.clone_dtoh(&lse)?;
        for r in 0..rows {
            let live = if shape == Shape::Packed { 2 + r } else { 2 };
            for (h, &reported_lse) in lse_host.iter().take(heads).enumerate() {
                let weight = |p: usize| (query(r, h) * p as f32 * scale).exp();
                let mass: f32 = (0..live).map(weight).sum();
                let sink = if h == 0 { 1.0f32 } else { -0.5 };
                let denom = mass + if shape == Shape::Sink { sink.exp() } else { 0. };
                if matches!(shape, Shape::Ring256 | Shape::Causal512) {
                    ensure!(
                        (reported_lse - mass.ln()).abs() < 2e-6,
                        "incorrect decode logsumexp"
                    );
                }
                for d in 0..width {
                    let x = (0..live).map(|p| weight(p) * value(p, d)).sum::<f32>() / denom;
                    let actual = got[r * stride + h * width + d];
                    let expected = words.encode(x);
                    if shape == Shape::Full && !weighted && h == 0 && d == 0 {
                        ensure!(
                            actual == 0x4000,
                            "equal-score decode expected 0x4000, got {actual:#06x}"
                        );
                    }
                    ensure!(
                        expected.abs_diff(actual) <= 1,
                        "{shape:?} row={r} head={h} dim={d} expected={expected:#06x} actual={actual:#06x}"
                    );
                }
                for p in 0..live {
                    let idx = (r * heads + h) * parts + p;
                    let base = 2 * rows * heads * parts;
                    ensure!(
                        (partial[idx] - query(r, h) * p as f32 * scale).abs() < 2e-6
                            && partial[base + idx * width] == value(p, 0),
                        "wrong logical KV slot or Q/K word at {r}/{h}/{p}"
                    );
                }
            }
            ensure!(
                got[r * stride + heads * width..(r + 1) * stride]
                    .iter()
                    .all(|&x| x == 0x5555)
            );
        }
        if shape == Shape::Full && !weighted {
            let kernel = module.load_function("attention_sink_rescale")?;
            let logsum = stream.clone_htod(&[2f32.ln(); 2])?;
            unsafe {
                stream
                    .launch_builder(&kernel)
                    .arg(&logsum)
                    .arg(&sinks)
                    .arg(&mut out)
                    .arg(&1i32)
                    .arg(&hi)
                    .launch(config((1, 1, 1), 128, 0))?;
            }
            let rescaled = stream.clone_dtoh(&out)?;
            for (i, &x) in got.iter().enumerate() {
                let sink = if i < width { 1.0f32 } else { -0.5 };
                let expected = words.encode(words.read(x) / (1. + sink.exp() / 2.));
                ensure!(
                    rescaled[i].abs_diff(expected) <= 1,
                    "wrong physical sink rescale"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an exclusive CUDA device and compute_75 attention PTX on newer hardware"]
    fn decode_physical_words_gpu() -> Result<()> {
        ensure!(std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"));
        let device = crate::backend::cuda::Device::new(0)?;
        let native = cubin::module(&device.ctx, "attention")?;
        let sm = cubin::capability(&device.ctx)?;
        let mut arms = Vec::new();
        if sm >= 80 {
            let image = std::env::var_os("FF_DECODE_COMPUTE75_PTX")
                .context("missing compute_75 attention fixture")?;
            arms.push((
                Words::Half,
                device
                    .ctx
                    .load_module(cudarc::nvrtc::Ptx::from_file(std::path::PathBuf::from(
                        image,
                    )))?,
            ));
            arms.push((Words::Bfloat, native));
        } else {
            arms.push((Words::Half, native));
        }
        ensure!(
            bf16::from_f32(
                (bf16::from_bits(0x3c00).to_f32() + bf16::from_bits(0x4200).to_f32()) / 2.
            )
            .to_bits()
                == 0x4180
        );
        for (words, module) in arms {
            for shape in [
                Shape::Full,
                Shape::Window,
                Shape::Sink,
                Shape::Ring256,
                Shape::Causal512,
                Shape::Packed,
            ] {
                for weighted in [false, true] {
                    for pack in [1, 2] {
                        check_decode_words(&device.stream, &module, shape, words, weighted, pack)?;
                    }
                }
                println!(
                    "PASS {shape:?} packed heads 1/2, equal and nonuniform scores, physical output and KV order"
                );
            }
        }
        Ok(())
    }
}
