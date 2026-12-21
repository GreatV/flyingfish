use super::FeedForward;
use super::encoder::{EncoderAudioRequest, EncoderAudioRuntime, StreamSyncGuard};
use crate::backend::gpu::contracts::{RowDomain, SeqRef, TensorMut};
use crate::backend::gpu::models::vision::{dense_at, stage_view};
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::common::{RmsMode, RmsOptions, flat, grid};
use crate::backend::gpu::ops::linear::{ClippedLinear, LinearBiasMode};
use crate::backend::gpu::{CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::sync::Arc;

impl EncoderAudioRuntime {
    fn activate(
        &self,
        s: &Arc<CudaStream>,
        slab: &CudaSlice<bf16>,
        offsets: (usize, usize),
        dims: (u32, u32),
        mode: i32,
    ) -> Result<()> {
        let (rows, width) = dims;
        let out_elems = (rows as usize)
            .checked_mul(width as usize)
            .context("audio activation output extent overflow")?;
        let in_elems = if mode == 2 {
            out_elems
                .checked_mul(2)
                .context("audio GLU input extent overflow")?
        } else {
            out_elems
        };
        let in_end = offsets
            .0
            .checked_add(in_elems)
            .context("audio activation input offset overflow")?;
        let out_end = offsets
            .1
            .checked_add(out_elems)
            .context("audio activation output offset overflow")?;
        ensure!(
            in_end <= slab.len() && out_end <= slab.len(),
            "audio activation slice exceeds workspace slab"
        );
        unsafe {
            s.launch_builder(&self.ops.activation)
                .arg(&slab.slice(offsets.0..in_end))
                .arg(&slab.slice(offsets.1..out_end))
                .arg(&rows)
                .arg(&width)
                .arg(&mode)
                .launch(flat(out_elems))?;
        }
        Ok(())
    }

    fn clamp(
        &self,
        s: &Arc<CudaStream>,
        slab: &CudaSlice<bf16>,
        offsets: (usize, usize),
        rows: u32,
    ) -> Result<()> {
        let count = u64::from(rows) * u64::from(self.config.hidden);
        let elems = usize::try_from(count).context("audio clamp extent overflow")?;
        let in_end = offsets
            .0
            .checked_add(elems)
            .context("audio clamp input offset overflow")?;
        let out_end = offsets
            .1
            .checked_add(elems)
            .context("audio clamp output offset overflow")?;
        ensure!(
            in_end <= slab.len() && out_end <= slab.len(),
            "audio clamp slice exceeds workspace slab"
        );
        unsafe {
            s.launch_builder(&self.ops.clamp)
                .arg(&slab.slice(offsets.0..in_end))
                .arg(&slab.slice(offsets.1..out_end))
                .arg(&count)
                .arg(&self.clip[0])
                .arg(&self.clip[1])
                .launch(flat(elems))?;
        }
        Ok(())
    }

    fn norm(
        &self,
        s: &Arc<CudaStream>,
        domain: RowDomain,
        slab: &CudaSlice<bf16>,
        offsets: (usize, usize),
        weight: &CudaSlice<bf16>,
        width: u32,
    ) -> Result<()> {
        let rows = domain.row_capacity;
        self.common.norm.rms_with(
            s,
            domain,
            dense_at(slab, s, [rows, 1, width], offsets.0)?,
            stage_view(weight, s, [width])?,
            &mut TensorMut(dense_at(slab, s, [rows, 1, width], offsets.1)?),
            RmsOptions {
                mode: RmsMode::Unrounded,
                eps: self.config.rms_eps,
            },
        )
    }

    fn branch(
        &self,
        s: &Arc<CudaStream>,
        work: &EncoderAudioRequest,
        weight: &CudaSlice<bf16>,
        rows: u32,
        scale: f32,
    ) -> Result<()> {
        let elems = (rows as usize)
            .checked_mul(self.config.hidden as usize)
            .context("audio branch extent overflow")?;
        let h_end = work
            .layout
            .hidden
            .checked_add(elems)
            .context("audio branch hidden offset overflow")?;
        let d_end = work
            .layout
            .delta
            .checked_add(elems)
            .context("audio branch delta offset overflow")?;
        ensure!(
            h_end <= work.slab.len() && d_end <= work.slab.len(),
            "audio branch slice exceeds workspace slab"
        );
        unsafe {
            s.launch_builder(&self.ops.branch)
                .arg(&work.slab.slice(work.layout.hidden..h_end))
                .arg(&work.slab.slice(work.layout.delta..d_end))
                .arg(weight)
                .arg(&self.config.hidden)
                .arg(&self.config.rms_eps)
                .arg(&self.config.gradient_clip)
                .arg(&scale)
                .launch(grid(rows as usize, 256))?;
        }
        Ok(())
    }

    fn feed_forward(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        work: &EncoderAudioRequest,
        ff: &FeedForward,
        domain: RowDomain,
        mut trace: Option<(&mut crate::format::trace::Trace, &str)>,
    ) -> Result<()> {
        let rows = domain.row_capacity;
        let h = self.config.hidden;
        let l = work.layout;
        self.clamp(s, &work.slab, (l.hidden, l.delta), rows)?;
        self.norm(s, domain, &work.slab, (l.delta, l.norm), &ff.pre, h)?;
        if let Some((trace, prefix)) = trace.as_mut() {
            Self::trace_slab(
                s,
                &mut Some(trace),
                || format!("{prefix}.pre"),
                &work.slab,
                l.norm,
                (rows, h),
            )?;
        }
        self.linear(s, blas, work, &ff.up, (l.norm, l.expanded), rows)?;
        if let Some((trace, prefix)) = trace.as_mut() {
            Self::trace_slab(
                s,
                &mut Some(trace),
                || format!("{prefix}.up"),
                &work.slab,
                l.expanded,
                (rows, h * 4),
            )?;
        }
        self.activate(s, &work.slab, (l.expanded, l.expanded), (rows, h * 4), 1)?;
        if let Some((trace, prefix)) = trace.as_mut() {
            Self::trace_slab(
                s,
                &mut Some(trace),
                || format!("{prefix}.act"),
                &work.slab,
                l.expanded,
                (rows, h * 4),
            )?;
        }
        self.linear(s, blas, work, &ff.down, (l.expanded, l.delta), rows)?;
        if let Some((trace, prefix)) = trace.as_mut() {
            Self::trace_slab(
                s,
                &mut Some(trace),
                || format!("{prefix}.down"),
                &work.slab,
                l.delta,
                (rows, h),
            )?;
        }
        self.branch(s, work, &ff.post, rows, self.config.residual_weight)
    }

    fn linear(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        work: &EncoderAudioRequest,
        weight: &ClippedLinear,
        offsets: (usize, usize),
        rows: u32,
    ) -> Result<()> {
        let input_view = dense_at(&work.slab, s, [rows, weight.shape[1]], offsets.0)?;
        let scratch_view = if weight.bounds.is_some() {
            dense_at(&work.slab, s, [rows, weight.shape[1]], work.layout.clipped)?
        } else {
            input_view
        };
        weight.run(
            s,
            blas,
            &self.ops.clamp,
            input_view,
            TensorMut(scratch_view),
            &mut TensorMut(dense_at(&work.slab, s, [rows, weight.shape[0]], offsets.1)?),
        )
    }

    pub(in crate::backend::gpu) fn encode(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        work: EncoderAudioRequest,
        features: &CudaSlice<bf16>,
        mut trace: Option<&mut crate::format::trace::Trace>,
    ) -> Result<()> {
        ensure!(
            Arc::ptr_eq(s, blas.stream()),
            "audio encode stream differs from BLAS stream"
        );
        let mut sync_guard = StreamSyncGuard {
            stream: s,
            armed: true,
        };
        let a = &self.config;
        let h = a.hidden;
        let l = work.layout;
        for (clip_index, clip) in work.clips.iter().enumerate() {
            let rows = clip.frames.div_ceil(4);
            let domain = RowDomain {
                meta: SeqRef {
                    ptr: clip.meta_indices.device_ptr(s).0,
                },
                row_base: 0,
                row_capacity: rows,
            };
            for i in 0..2 {
                let (time, frequency, channels, input) = if i == 0 {
                    (clip.frames, 128u32, 1, clip.input.slice(..))
                } else {
                    let t1 = clip.frames.div_ceil(2);
                    let sub0_elems = (t1 as usize)
                        .checked_mul(64)
                        .and_then(|n| n.checked_mul(a.subsample_channels[0] as usize))
                        .context("audio subsample0 extent overflow")?;
                    let sub0_end = l
                        .sub
                        .checked_add(sub0_elems)
                        .context("audio subsample0 offset overflow")?;
                    (
                        t1,
                        64,
                        a.subsample_channels[0],
                        work.slab.slice(l.sub..sub0_end),
                    )
                };
                let out_h = time.div_ceil(2);
                let out_rows = out_h
                    .checked_mul(frequency.div_ceil(2))
                    .context("audio subsample output rows overflow")?;
                let width = a.subsample_channels[i];
                let patch_elems = (out_rows as usize)
                    .checked_mul(channels as usize)
                    .and_then(|n| n.checked_mul(9))
                    .context("audio patch extent overflow")?;
                let mask_start = clip.mask_offsets[i];
                let mask_end = mask_start + clip.mask_lens[i];
                unsafe {
                    s.launch_builder(&self.ops.patch)
                        .arg(&input)
                        .arg(&clip.masks.slice(mask_start..mask_end))
                        .arg(&work.slab.slice(l.patch..l.patch + patch_elems))
                        .arg(&time)
                        .arg(&frequency)
                        .arg(&channels)
                        .arg(&3u32)
                        .arg(&3u32)
                        .arg(&2u32)
                        .arg(&2u32)
                        .arg(&1u32)
                        .arg(&1u32)
                        .arg(&1u32)
                        .arg(&1u32)
                        .arg(&0u32)
                        .arg(&out_h)
                        .launch(flat(patch_elems))?;
                }
                let patch_view = dense_at(&work.slab, s, [out_rows, channels * 9], l.patch)?;
                self.subsample[i].0.run(
                    s,
                    blas,
                    &self.ops.clamp,
                    patch_view,
                    TensorMut(patch_view),
                    &mut TensorMut(dense_at(&work.slab, s, [out_rows, width], l.sub)?),
                )?;
                let sub_view = dense_at(&work.slab, s, [out_rows, 1, width], l.sub)?;
                self.common.norm.layer_norm(
                    s,
                    sub_view,
                    stage_view(&self.subsample[i].1, s, [width])?,
                    stage_view(&self.zeros, s, [width])?,
                    &mut TensorMut(sub_view),
                    a.rms_eps,
                )?;
                self.activate(s, &work.slab, (l.sub, l.sub), (out_rows, width), 0)?;
                Self::trace_slab(
                    s,
                    &mut trace,
                    || format!("audio.{clip_index}.subsample{i}"),
                    &work.slab,
                    l.sub,
                    (out_rows, width),
                )?;
            }
            self.linear(s, blas, &work, &self.input, (l.sub, l.hidden), rows)?;
            Self::trace_slab(
                s,
                &mut trace,
                || format!("audio.{clip_index}.input"),
                &work.slab,
                l.hidden,
                (rows, h),
            )?;
            let row_h_elems = (rows as usize)
                .checked_mul(h as usize)
                .context("audio hidden extent overflow")?;
            let m2_start = clip.mask_offsets[2];
            let m2_end = m2_start + clip.mask_lens[2];
            for (index, block) in self.blocks.iter().enumerate() {
                let prefix = if index == 0 && trace.is_some() {
                    Some(format!("audio.{clip_index}.ff1"))
                } else {
                    None
                };
                self.feed_forward(
                    s,
                    blas,
                    &work,
                    &block.ff[0],
                    domain,
                    trace.as_deref_mut().zip(prefix.as_deref()),
                )?;
                if index == 0 {
                    Self::trace_slab(
                        s,
                        &mut trace,
                        || format!("audio.{clip_index}.ff1"),
                        &work.slab,
                        l.hidden,
                        (rows, h),
                    )?;
                }
                self.clamp(s, &work.slab, (l.hidden, l.delta), rows)?;
                self.norm(
                    s,
                    domain,
                    &work.slab,
                    (l.delta, l.norm),
                    &block.pre_attention,
                    h,
                )?;
                for (projection, out_off) in block.projections[..3].iter().zip(l.qkv) {
                    self.linear(s, blas, &work, projection, (l.norm, out_off), rows)?;
                }
                let q_scale = (128_f64.powf(-0.5) / std::f64::consts::LN_2) as f32;
                let k_scale = (1_f64.exp().ln_1p() / std::f64::consts::LN_2) as f32;
                unsafe {
                    s.launch_builder(&self.ops.attention)
                        .arg(&work.slab.slice(l.qkv[0]..l.qkv[0] + row_h_elems))
                        .arg(&work.slab.slice(l.qkv[1]..l.qkv[1] + row_h_elems))
                        .arg(&work.slab.slice(l.qkv[2]..l.qkv[2] + row_h_elems))
                        .arg(&block.relative)
                        .arg(&block.scale)
                        .arg(&clip.masks.slice(m2_start..m2_end))
                        .arg(&work.slab.slice(l.core..l.core + row_h_elems))
                        .arg(&rows)
                        .arg(&a.heads)
                        .arg(&a.chunk)
                        .arg(&a.context_left)
                        .arg(&q_scale)
                        .arg(&k_scale)
                        .arg(&a.logit_cap)
                        .arg(&a.invalid_logit)
                        .launch(LaunchConfig {
                            grid_dim: (rows, a.heads, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                }
                self.linear(
                    s,
                    blas,
                    &work,
                    &block.projections[3],
                    (l.core, l.delta),
                    rows,
                )?;
                self.branch(s, &work, &block.post_attention, rows, 1.0)?;
                if index == 0 {
                    Self::trace_slab(
                        s,
                        &mut trace,
                        || format!("audio.{clip_index}.attention"),
                        &work.slab,
                        l.hidden,
                        (rows, h),
                    )?;
                }
                self.norm(
                    s,
                    domain,
                    &work.slab,
                    (l.hidden, l.norm),
                    &block.conv_pre,
                    h,
                )?;
                self.linear(
                    s,
                    blas,
                    &work,
                    &block.conv_start,
                    (l.norm, l.expanded),
                    rows,
                )?;
                self.activate(s, &work.slab, (l.expanded, l.norm), (rows, h), 2)?;
                unsafe {
                    s.launch_builder(&self.ops.depthwise)
                        .arg(&work.slab.slice(l.norm..l.norm + row_h_elems))
                        .arg(&block.depthwise)
                        .arg(&work.slab.slice(l.core..l.core + row_h_elems))
                        .arg(&rows)
                        .arg(&h)
                        .arg(&a.conv_kernel)
                        .launch(flat(row_h_elems))?;
                }
                self.clamp(s, &work.slab, (l.core, l.delta), rows)?;
                self.norm(
                    s,
                    domain,
                    &work.slab,
                    (l.delta, l.norm),
                    &block.conv_norm,
                    h,
                )?;
                self.activate(s, &work.slab, (l.norm, l.norm), (rows, h), 1)?;
                self.linear(s, blas, &work, &block.conv_end, (l.norm, l.delta), rows)?;
                unsafe {
                    s.launch_builder(&self.ops.residual)
                        .arg(&work.slab.slice(l.hidden..l.hidden + row_h_elems))
                        .arg(&work.slab.slice(l.delta..l.delta + row_h_elems))
                        .arg(&(u64::from(rows) * u64::from(h)))
                        .launch(flat(row_h_elems))?;
                }
                self.feed_forward(s, blas, &work, &block.ff[1], domain, None)?;
                if index == 0 {
                    Self::trace_slab(
                        s,
                        &mut trace,
                        || format!("audio.{clip_index}.ff2"),
                        &work.slab,
                        l.hidden,
                        (rows, h),
                    )?;
                }
                self.clamp(s, &work.slab, (l.hidden, l.delta), rows)?;
                self.norm(
                    s,
                    domain,
                    &work.slab,
                    (l.delta, l.hidden),
                    &block.final_norm,
                    h,
                )?;
                Self::trace_slab(
                    s,
                    &mut trace,
                    || format!("audio.{clip_index}.layer{index}"),
                    &work.slab,
                    l.hidden,
                    (rows, h),
                )?;
            }
            blas.linear_biased(
                stage_view(&self.output.weight, s, self.output.shape)?,
                stage_view(&self.output_bias, s, [a.output])?,
                dense_at(&work.slab, s, [rows, h], l.hidden)?,
                &mut TensorMut(dense_at(&work.slab, s, [rows, a.output], l.projected)?),
                LinearBiasMode::BeforeOutputRound,
            )?;
            Self::trace_slab(
                s,
                &mut trace,
                || format!("audio.{clip_index}.tower"),
                &work.slab,
                l.projected,
                (rows, a.output),
            )?;
            self.norm(
                s,
                domain,
                &work.slab,
                (l.projected, l.projected),
                &self.ones,
                a.output,
            )?;
            self.linear(
                s,
                blas,
                &work,
                &self.projection,
                (l.projected, l.features),
                rows,
            )?;
            Self::trace_slab(
                s,
                &mut trace,
                || format!("audio.{clip_index}.features"),
                &work.slab,
                l.features,
                (rows, self.width),
            )?;
            let start = clip
                .feature_start
                .checked_mul(self.width as usize)
                .context("audio feature offset overflow")?;
            let valid_elems = (clip.valid as usize)
                .checked_mul(self.width as usize)
                .context("audio valid feature extent overflow")?;
            let end = start
                .checked_add(valid_elems)
                .context("audio feature extent overflow")?;
            ensure!(
                end <= features.len(),
                "audio feature output exceeds allocation"
            );
            let feat_elems = (rows as usize)
                .checked_mul(self.width as usize)
                .context("audio gather input extent overflow")?;
            unsafe {
                s.launch_builder(&self.ops.gather)
                    .arg(&work.slab.slice(l.features..l.features + feat_elems))
                    .arg(&clip.meta_indices.slice(8..8 + clip.valid as usize))
                    .arg(&features.slice(start..end))
                    .arg(&clip.valid)
                    .arg(&rows)
                    .arg(&self.width)
                    .launch(flat(valid_elems))?;
            }
        }
        s.synchronize()?;
        sync_guard.armed = false;
        Ok(())
    }

    fn trace_slab(
        s: &Arc<CudaStream>,
        trace: &mut Option<&mut crate::format::trace::Trace>,
        name: impl FnOnce() -> String,
        slab: &CudaSlice<bf16>,
        offset: usize,
        dims: (u32, u32),
    ) -> Result<()> {
        if let Some(trace) = trace.as_mut() {
            let (rows, width) = dims;
            let count = (rows as usize)
                .checked_mul(width as usize)
                .context("audio trace extent overflow")?;
            let end = offset
                .checked_add(count)
                .context("audio trace offset overflow")?;
            ensure!(
                end <= slab.len(),
                "audio trace slice exceeds workspace slab"
            );
            let values = s.clone_dtoh(&slab.slice(offset..end))?;
            trace.add(
                name(),
                vec![rows as usize, width as usize],
                values.into_iter().map(bf16::to_f32).collect(),
            )?;
        }
        Ok(())
    }
}
