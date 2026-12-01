//! Model-independent mHC runtime: the stream and pre-mix row state, the
//! setup-bound execution semantics and the Hc stage execution of the frozen
//! nine-stage layer program (model.py Block; modeling_glm5_next.py; mHC
//! arXiv 2512.24880).
use crate::backend::cuda::contracts::{Tensor, TensorMut, dense_layout, view};
use crate::backend::cuda::mhc::{
    HcCombOrientation, HcFnDtype, HcFnW, HcMixes, HcParams, HcRounding, HcUpdate, HcWeights,
    MhcOps, mix_rows, validate_params,
};
use crate::backend::cuda::ops::flat;
use crate::backend::cuda::{copy, cubin};
use crate::backend::gpu::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, PushKernelArg,
};
use crate::model::{HcPrePolicy, HcPreSource, HcSublayer};
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::{mem::size_of, sync::Arc};

/// Setup-bound mHC execution semantics, derived from the model spec once at
/// binding time and fixed for the runtime's lifetime.
#[derive(Clone, Copy, Debug)]
pub struct HcBinding {
    /// Mixer parameters: mult, hidden, iters, eps, norm_eps.
    pub params: HcParams,
    /// Pre-mix source of each HcPre stage.
    pub policy: HcPrePolicy,
    /// Update coefficient rounding.
    pub rounding: HcRounding,
    /// Update comb application orientation.
    pub orientation: HcCombOrientation,
    /// fn projection storage dtype.
    pub fn_dtype: HcFnDtype,
}

pub fn glm_binding(spec: &crate::model_spec::ModelSpec) -> Result<HcBinding> {
    let config = spec
        .glm5_next
        .as_ref()
        .context("GLM configuration missing")?;
    Ok(HcBinding {
        params: HcParams {
            mult: config.hc_mult,
            hidden: spec.hidden,
            iters: config.hc_sinkhorn_iters,
            eps: config.hc_eps,
            norm_eps: spec.rms_eps,
        },
        policy: crate::model::hc_pre_policy(spec.architecture)?,
        rounding: HcRounding::PostCombBf16,
        orientation: HcCombOrientation::Transposed,
        fn_dtype: HcFnDtype::Bf16,
    })
}

/// Owned device weight bytes of one mHC sublayer instance: fn in the bound
/// dtype, base and scale F32; the audited manifest F32/BF16 path
/// (`Loader::load_bytes`) uploads them byte-exact.
pub struct HcSublayerWeights {
    pub fn_w: CudaSlice<u8>,
    pub base: CudaSlice<u8>,
    pub scale: CudaSlice<u8>,
}

/// mHC weights of one backbone layer: the attention and FFN instances.
pub struct HcLayerWeights {
    pub attn: HcSublayerWeights,
    pub ffn: HcSublayerWeights,
}

pub struct HcRuntime {
    pair: StreamPair,
    ops: MhcOps,
    embed_streams: CudaFunction,
    pub(crate) binding: HcBinding,
    weights: Vec<Option<HcLayerWeights>>,
    rows: usize,
    /// `[rows, mult*hidden]` bf16, dense `[rows, mult, hidden]` per row.
    pub(crate) stream: CudaSlice<bf16>,
    stream_next: CudaSlice<bf16>,
    /// `[rows, mult]` f32 pre-mix carried across layers; bound when the
    /// attention HcPre collapses with `HcPreSource::Carried`.
    pub(crate) carry: Option<CudaSlice<f32>>,
    /// `[rows, mult]` f32 attention pre of the current layer; bound when the
    /// FFN HcPre collapses with `HcPreSource::AttentionOwn`.
    pub(crate) attn_pre: Option<CudaSlice<f32>>,
    /// `[rows, mult]` f32 pre mixer output of the in-flight sublayer.
    pub(crate) mix_pre: CudaSlice<f32>,
    /// `[rows, mult]` f32 uniform coefficients for the final stream mean.
    head_pre: CudaSlice<f32>,
    /// `[rows, mult]` f32 post mixer output of the in-flight sublayer.
    pub(crate) mix_post: CudaSlice<f32>,
    /// `[rows, mult*mult]` f32 combination matrix, rows indexed `[j=out, k=in]`.
    pub(crate) mix_comb: CudaSlice<f32>,
    mix_partials: Option<CudaSlice<f32>>,
    mix_f32: Option<CudaSlice<f32>>,
    /// `[rows, mult]` f32 constant one-hot on copy 0: the carried pre-mix of
    /// the first layer of a forward; bound with the carry.
    one_hot: Option<CudaSlice<f32>>,
}

#[derive(Clone, Copy)]
enum StreamPair {
    Standalone,
    Attention,
    Ffn(usize),
}

#[cfg(feature = "cuda")]
pub(crate) struct HcCheckpoint {
    stream: CudaSlice<bf16>,
    mixes: Vec<CudaSlice<f32>>,
    rows: usize,
}

#[cfg(feature = "cuda")]
impl HcCheckpoint {
    pub(crate) fn bytes(&self) -> usize {
        self.stream.len() * 2 + self.mixes.iter().map(|v| v.len() * 4).sum::<usize>()
    }
}

/// Dense view over one owned weight-byte allocation.
fn weights_view<T: Copy, const R: usize>(
    bytes: &CudaSlice<u8>,
    s: &Arc<CudaStream>,
    shape: [u32; R],
    name: &str,
) -> Result<Tensor<T, R>> {
    let (stride, count) = dense_layout(shape)?;
    let span = count
        .checked_mul(size_of::<T>() as u64)
        .context("mHC weight byte count overflow")?;
    ensure!(
        u64::try_from(bytes.len())? == span,
        "mHC {name} allocation holds {} bytes; shape {shape:?} needs {span}",
        bytes.len()
    );
    let (ptr, _) = bytes.device_ptr(s);
    unsafe { Tensor::new(ptr, shape, stride, span) }
}

/// Constant one-hot pre-mix device buffer: 1.0 on copy 0 of every row.
fn alloc_one_hot(s: &Arc<CudaStream>, rows: usize, mult: usize) -> Result<CudaSlice<f32>> {
    let mut one_hot = vec![0.0f32; rows * mult];
    for row in one_hot.chunks_mut(mult) {
        row[0] = 1.0;
    }
    let mut buffer = s.alloc_zeros(rows * mult)?;
    s.memcpy_htod(&one_hot, &mut buffer.slice_mut(..rows * mult))?;
    Ok(buffer)
}

impl HcRuntime {
    #[cfg(feature = "cuda")]
    fn state_f32(&self) -> impl Iterator<Item = &CudaSlice<f32>> {
        self.carry.iter().chain(self.attn_pre.iter()).chain([
            &self.mix_pre,
            &self.mix_post,
            &self.mix_comb,
        ])
    }

    #[cfg(feature = "cuda")]
    fn state_f32_mut(&mut self) -> impl Iterator<Item = &mut CudaSlice<f32>> {
        self.carry
            .iter_mut()
            .chain(self.attn_pre.iter_mut())
            .chain([&mut self.mix_pre, &mut self.mix_post, &mut self.mix_comb])
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn checkpoint(&self, rows: usize, s: &Arc<CudaStream>) -> Result<HcCheckpoint> {
        self.check_rows(rows)?;
        Ok(HcCheckpoint {
            stream: s.alloc_zeros(rows * self.stream.len() / self.rows)?,
            mixes: self
                .state_f32()
                .map(|v| Ok(s.alloc_zeros(rows * v.len() / self.rows)?))
                .collect::<Result<_>>()?,
            rows,
        })
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn save_checkpoint(
        &self,
        saved: &mut HcCheckpoint,
        s: &Arc<CudaStream>,
    ) -> Result<()> {
        self.check_rows(saved.rows)?;
        s.memcpy_dtod(&self.stream.slice(..saved.stream.len()), &mut saved.stream)?;
        for (live, saved) in self.state_f32().zip(&mut saved.mixes) {
            s.memcpy_dtod(&live.slice(..saved.len()), saved)?;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn select_checkpoint(
        &mut self,
        saved: &HcCheckpoint,
        accepted: usize,
        s: &Arc<CudaStream>,
    ) -> Result<()> {
        ensure!(accepted <= saved.rows, "mHC prefix outside checkpoint");
        copy::select_prefix_row(
            s,
            &mut self.stream,
            &saved.stream,
            self.binding.params.mult as usize * self.binding.params.hidden as usize,
            accepted,
        )?;
        let live_rows = self.rows;
        for (live, saved_mix) in self.state_f32_mut().zip(&saved.mixes) {
            let width = live.len() / live_rows;
            copy::select_prefix_row(s, live, saved_mix, width, accepted)?;
        }
        Ok(())
    }

    /// Allocates the runtime state for `layers` layers and `rows` rows under
    /// one fixed binding; the per-layer weights are bound separately.
    pub fn new(
        ctx: &Arc<CudaContext>,
        s: &Arc<CudaStream>,
        binding: HcBinding,
        layers: usize,
        rows: usize,
    ) -> Result<Self> {
        let mult = binding.params.mult;
        let basis = u32::try_from(mix_rows(mult)).context("mHC basis rows exceed u32")?;
        validate_params(
            &binding.params,
            basis,
            mult * binding.params.hidden,
            basis,
            3,
        )?;
        ensure!(layers > 0, "mHC runtime needs at least one layer");
        ensure!(
            rows > 0,
            "mHC runtime needs at least one row (workspace capacity)"
        );
        let (mult, hidden) = (mult as usize, binding.params.hidden as usize);
        let carries = binding.policy.attention == HcPreSource::Carried;
        Ok(Self {
            pair: StreamPair::Standalone,
            ops: MhcOps::new(ctx)?,
            embed_streams: cubin::module(ctx, "embed")?.load_function("embed_streams")?,
            binding,
            weights: (0..layers).map(|_| None).collect(),
            rows,
            stream: s.alloc_zeros(rows * mult * hidden)?,
            stream_next: s.alloc_zeros(rows * mult * hidden)?,
            carry: if carries {
                Some(s.alloc_zeros(rows * mult)?)
            } else {
                None
            },
            attn_pre: if binding.policy.ffn == HcPreSource::AttentionOwn {
                Some(s.alloc_zeros(rows * mult)?)
            } else {
                None
            },
            mix_pre: s.alloc_zeros(rows * mult)?,
            head_pre: s.clone_htod(&vec![1.0 / mult as f32; rows * mult])?,
            mix_post: s.alloc_zeros(rows * mult)?,
            mix_comb: s.alloc_zeros(rows * mult * mult)?,
            mix_partials: if binding.fn_dtype == HcFnDtype::Bf16 {
                Some(s.alloc_zeros(rows * (basis as usize + 1))?)
            } else {
                None
            },
            mix_f32: None,
            one_hot: if carries {
                Some(alloc_one_hot(s, rows, mult)?)
            } else {
                None
            },
        })
    }

    pub(crate) fn prepare_f32_blas(
        &mut self,
        s: &Arc<CudaStream>,
        blas: &super::blas::Blas,
    ) -> Result<()> {
        ensure!(
            self.binding.fn_dtype == HcFnDtype::F32
                && self.binding.params.mult == 4
                && self.mix_f32.is_none()
                && self.mix_partials.is_none(),
            "mHC F32 preparation requires an unprepared four-stream F32 runtime"
        );
        let width = self.binding.params.mult as usize * self.binding.params.hidden as usize;
        ensure!(
            self.rows <= i32::MAX as usize && width <= i32::MAX as usize,
            "mHC F32 shape exceeds kernel dimensions"
        );
        self.mix_f32 = Some(
            s.alloc_zeros(
                self.rows
                    .checked_mul(width)
                    .context("mHC F32 input capacity overflow")?,
            )?,
        );
        self.mix_partials = Some(
            s.alloc_zeros(
                self.rows
                    .checked_mul(25)
                    .context("mHC F32 partial capacity overflow")?,
            )?,
        );
        let weights = self.hc_weights(s, 0, HcSublayer::Attention)?;
        let HcFnW::F32(weight) = weights.fn_w else {
            anyhow::bail!("mHC F32 weights missing")
        };
        blas.linear_f32(
            weight,
            view(
                self.mix_f32.as_ref().context("mHC F32 input missing")?,
                s,
                0,
                [self.rows as u32, width as u32],
                [width as u64, 1],
            )?,
            &mut TensorMut(view(
                self.mix_partials
                    .as_ref()
                    .context("mHC F32 partials missing")?,
                s,
                0,
                [self.rows as u32, 24],
                [24, 1],
            )?),
        )
    }

    /// Binds the weight bytes of one backbone layer.
    pub fn bind_layer(
        &mut self,
        layer: usize,
        attn: HcSublayerWeights,
        ffn: HcSublayerWeights,
    ) -> Result<()> {
        ensure!(
            layer < self.weights.len(),
            "mHC layer {layer} is outside the bound {} layers",
            self.weights.len()
        );
        self.weights[layer] = Some(HcLayerWeights { attn, ffn });
        Ok(())
    }

    fn check_rows(&self, rows: usize) -> Result<()> {
        ensure!(
            rows > 0 && rows <= self.rows,
            "mHC row count {rows} is outside the runtime capacity {}",
            self.rows
        );
        Ok(())
    }

    fn sublayer(&self, layer: usize, sublayer: HcSublayer) -> Result<&HcSublayerWeights> {
        let weights = self
            .weights
            .get(layer)
            .with_context(|| format!("mHC layer {layer} has no bound weights"))?
            .as_ref()
            .context("mHC layer {layer} has no bound weights")?;
        Ok(match sublayer {
            HcSublayer::Attention => &weights.attn,
            HcSublayer::Ffn => &weights.ffn,
        })
    }

    fn hc_weights(
        &self,
        s: &Arc<CudaStream>,
        layer: usize,
        sublayer: HcSublayer,
    ) -> Result<HcWeights> {
        let sub = self.sublayer(layer, sublayer)?;
        let mult = self.binding.params.mult;
        let basis = u32::try_from(mix_rows(mult)).context("mHC basis rows exceed u32")?;
        let fn_w = match self.binding.fn_dtype {
            HcFnDtype::F32 => HcFnW::F32(weights_view(
                &sub.fn_w,
                s,
                [basis, mult * self.binding.params.hidden],
                "fn f32",
            )?),
            HcFnDtype::Bf16 => HcFnW::Bf16(weights_view(
                &sub.fn_w,
                s,
                [basis, mult * self.binding.params.hidden],
                "fn bf16",
            )?),
        };
        Ok(HcWeights {
            fn_w,
            base: weights_view(&sub.base, s, [basis], "base")?,
            scale: weights_view(&sub.scale, s, [3], "scale")?,
        })
    }

    /// Host copy of one sublayer's fn, base and scale bytes as uploaded.
    #[cfg(test)]
    pub(crate) fn sublayer_weight_host(
        &self,
        s: &Arc<CudaStream>,
        layer: usize,
        sublayer: HcSublayer,
    ) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
        let weights = self.sublayer(layer, sublayer)?;
        Ok((
            s.clone_dtoh(&weights.fn_w)?,
            s.clone_dtoh(&weights.base)?,
            s.clone_dtoh(&weights.scale)?,
        ))
    }

    fn stream_view(&self, s: &Arc<CudaStream>, rows: usize) -> Result<Tensor<bf16, 3>> {
        let (mult, hidden) = (self.binding.params.mult, self.binding.params.hidden);
        view(
            &self.stream,
            s,
            0,
            [rows as u32, mult, hidden],
            [u64::from(mult * hidden), u64::from(hidden), 1],
        )
    }

    fn mix_views(
        &self,
        s: &Arc<CudaStream>,
        rows: usize,
    ) -> Result<(Tensor<f32, 2>, Tensor<f32, 2>, Tensor<f32, 3>)> {
        let mult = self.binding.params.mult;
        Ok((
            view(
                &self.mix_pre,
                s,
                0,
                [rows as u32, mult],
                [u64::from(mult), 1],
            )?,
            view(
                &self.mix_post,
                s,
                0,
                [rows as u32, mult],
                [u64::from(mult), 1],
            )?,
            view(
                &self.mix_comb,
                s,
                0,
                [rows as u32, mult, mult],
                [u64::from(mult * mult), u64::from(mult), 1],
            )?,
        ))
    }

    /// HcPre: the sublayer's mixes from the pre-collapse stream, the collapse
    /// into the sublayer input, then the pre-mix carry update — under the
    /// Carried policy the FFN pre crosses to the next layer's attention
    /// collapse, under AttentionOwn the attention pre feeds this layer's FFN
    /// collapse, under Own the collapse consumes the just-computed pre itself
    /// and no pre crosses sublayers.
    pub fn hc_pre(
        &mut self,
        s: &Arc<CudaStream>,
        layer: usize,
        sublayer: HcSublayer,
        source: HcPreSource,
        rows: usize,
        x: &mut CudaSlice<bf16>,
    ) -> Result<()> {
        self.check_rows(rows)?;
        let weights = self.hc_weights(s, layer, sublayer)?;
        let (pre, post, comb) = self.mix_views(s, rows)?;
        self.ops.mixes(
            s,
            self.stream_view(s, rows)?,
            &weights,
            &self.binding.params,
            HcMixes {
                partials: self
                    .mix_partials
                    .as_ref()
                    .map(|buffer| {
                        let width = mix_rows(self.binding.params.mult) as u32 + 1;
                        view(buffer, s, 0, [rows as u32, width], [u64::from(width), 1])
                            .map(TensorMut)
                    })
                    .transpose()?,
                pre: &mut TensorMut(pre),
                post: &mut TensorMut(post),
                comb: &mut TensorMut(comb),
            },
        )?;
        self.collapse_pre(s, sublayer, source, rows, x)
    }

    pub(crate) fn hc_pre_blas(
        &mut self,
        s: &Arc<CudaStream>,
        blas: &super::blas::Blas,
        stage: (usize, HcSublayer, HcPreSource),
        rows: usize,
        x: &mut CudaSlice<bf16>,
    ) -> Result<()> {
        let (layer, sublayer, source) = stage;
        self.check_rows(rows)?;
        let weights = self.hc_weights(s, layer, sublayer)?;
        let HcFnW::F32(weight) = weights.fn_w else {
            anyhow::bail!("mHC F32 weights missing")
        };
        let width = self.binding.params.mult * self.binding.params.hidden;
        let prepared = view(
            self.mix_f32.as_ref().context("mHC F32 input missing")?,
            s,
            0,
            [rows as u32, width],
            [u64::from(width), 1],
        )?;
        let partials = self
            .mix_partials
            .as_ref()
            .context("mHC F32 partials missing")?;
        self.ops.prepare_f32(
            s,
            self.stream_view(s, rows)?,
            &self.binding.params,
            (
                &mut TensorMut(prepared),
                &mut TensorMut(view(partials, s, rows * 24, [rows as u32], [1])?),
            ),
        )?;
        blas.linear_f32(
            weight,
            prepared,
            &mut TensorMut(view(partials, s, 0, [rows as u32, 24], [24, 1])?),
        )?;
        let (pre, post, comb) = self.mix_views(s, rows)?;
        self.ops.finish_f32(
            s,
            &weights,
            &self.binding.params,
            HcMixes {
                partials: Some(TensorMut(view(partials, s, 0, [rows as u32, 25], [25, 1])?)),
                pre: &mut TensorMut(pre),
                post: &mut TensorMut(post),
                comb: &mut TensorMut(comb),
            },
        )?;
        self.collapse_pre(s, sublayer, source, rows, x)
    }

    #[inline(always)]
    fn collapse_pre(
        &mut self,
        s: &Arc<CudaStream>,
        sublayer: HcSublayer,
        source: HcPreSource,
        rows: usize,
        x: &mut CudaSlice<bf16>,
    ) -> Result<()> {
        let mult = self.binding.params.mult;
        let pre_source = match source {
            HcPreSource::Carried => self
                .carry
                .as_ref()
                .context("mHC carried pre-mix is not bound: the policy allocates no carry")?,
            HcPreSource::AttentionOwn => self
                .attn_pre
                .as_ref()
                .context("mHC attention pre-mix is not bound: the policy allocates no attn_pre")?,
            HcPreSource::Own => &self.mix_pre,
        };
        let pre_view = view(pre_source, s, 0, [rows as u32, mult], [u64::from(mult), 1])?;
        self.ops.collapse(
            s,
            self.stream_view(s, rows)?,
            pre_view,
            &mut TensorMut(view(
                x,
                s,
                0,
                [rows as u32, self.binding.params.hidden],
                [u64::from(self.binding.params.hidden), 1],
            )?),
            self.binding.rounding == HcRounding::Fp32ResidualSum,
        )?;
        let count = rows * mult as usize;
        match sublayer {
            HcSublayer::Attention => {
                if let Some(attn_pre) = &mut self.attn_pre {
                    s.memcpy_dtod(
                        &self.mix_pre.slice(..count),
                        &mut attn_pre.slice_mut(..count),
                    )?;
                }
            }
            HcSublayer::Ffn => {
                if let Some(carry) = &mut self.carry {
                    s.memcpy_dtod(&self.mix_pre.slice(..count), &mut carry.slice_mut(..count))?;
                }
            }
        }
        Ok(())
    }

    /// Carried-policy final pre-mix; own-policy uniform residual-stream mean.
    pub fn collapse_final(
        &self,
        s: &Arc<CudaStream>,
        rows: usize,
        out: &mut CudaSlice<bf16>,
    ) -> Result<()> {
        self.check_rows(rows)?;
        let mult = self.binding.params.mult;
        let pre_view = view(
            if self.binding.policy.attention == HcPreSource::Carried {
                &self.mix_pre
            } else {
                &self.head_pre
            },
            s,
            0,
            [rows as u32, mult],
            [u64::from(mult), 1],
        )?;
        self.ops.collapse(
            s,
            self.stream_view(s, rows)?,
            pre_view,
            &mut TensorMut(view(
                out,
                s,
                0,
                [rows as u32, self.binding.params.hidden],
                [u64::from(self.binding.params.hidden), 1],
            )?),
            self.binding.rounding == HcRounding::Fp32ResidualSum,
        )
    }

    pub(crate) fn mean(
        &self,
        s: &Arc<CudaStream>,
        rows: usize,
        out: &mut CudaSlice<bf16>,
    ) -> Result<()> {
        self.check_rows(rows)?;
        let (m, h) = (self.binding.params.mult, self.binding.params.hidden);
        self.ops.collapse(
            s,
            self.stream_view(s, rows)?,
            view(&self.head_pre, s, 0, [rows as u32, m], [u64::from(m), 1])?,
            &mut TensorMut(view(out, s, 0, [rows as u32, h], [u64::from(h), 1])?),
            self.binding.rounding == HcRounding::Fp32ResidualSum,
        )
    }

    pub(crate) fn begin_stream_pair(&mut self) -> Result<()> {
        ensure!(
            matches!(self.pair, StreamPair::Standalone),
            "mHC stream pair already open"
        );
        self.pair = StreamPair::Attention;
        Ok(())
    }

    pub(crate) fn finish_stream_pair(
        &mut self,
        s: &Arc<CudaStream>,
        completed: bool,
    ) -> Result<()> {
        let state = std::mem::replace(&mut self.pair, StreamPair::Standalone);
        if let StreamPair::Ffn(rows) = state {
            std::mem::swap(&mut self.stream, &mut self.stream_next);
            self.publish_next(s, rows)?;
        }
        ensure!(
            !completed || matches!(state, StreamPair::Standalone),
            "incomplete mHC stream pair"
        );
        Ok(())
    }

    fn publish_next(&mut self, s: &Arc<CudaStream>, rows: usize) -> Result<()> {
        let count = rows * self.binding.params.mult as usize * self.binding.params.hidden as usize;
        s.memcpy_dtod(
            &self.stream_next.slice(..count),
            &mut self.stream.slice_mut(..count),
        )?;
        Ok(())
    }

    /// HcPost: residual update of the sublayer output into a new stream.
    pub fn hc_post(
        &mut self,
        s: &Arc<CudaStream>,
        layer: usize,
        sublayer: HcSublayer,
        rows: usize,
        out: &CudaSlice<bf16>,
    ) -> Result<()> {
        self.check_rows(rows)?;
        self.sublayer(layer, sublayer)?;
        match (self.pair, sublayer) {
            (StreamPair::Standalone, _) | (StreamPair::Attention, HcSublayer::Attention) => {}
            (StreamPair::Ffn(active), HcSublayer::Ffn) if active == rows => {}
            _ => anyhow::bail!("mHC stream pair stage or row count changed"),
        }
        let (_, post, comb) = self.mix_views(s, rows)?;
        let (mult, hidden) = (self.binding.params.mult, self.binding.params.hidden);
        self.ops.update(
            s,
            view(out, s, 0, [rows as u32, hidden], [u64::from(hidden), 1])?,
            self.stream_view(s, rows)?,
            HcUpdate {
                post,
                comb,
                rounding: self.binding.rounding,
                orientation: self.binding.orientation,
            },
            &mut TensorMut(view(
                &self.stream_next,
                s,
                0,
                [rows as u32, mult, hidden],
                [u64::from(mult * hidden), u64::from(hidden), 1],
            )?),
        )?;
        if matches!(self.pair, StreamPair::Standalone) {
            return self.publish_next(s, rows);
        }
        std::mem::swap(&mut self.stream, &mut self.stream_next);
        self.pair = match sublayer {
            HcSublayer::Attention => StreamPair::Ffn(rows),
            HcSublayer::Ffn => StreamPair::Standalone,
        };
        Ok(())
    }

    /// `mult` copies of each embedded row and the one-hot carried pre-mix on copy 0.
    pub fn begin_embedded(
        &mut self,
        s: &Arc<CudaStream>,
        rows: usize,
        embedded: &CudaSlice<bf16>,
    ) -> Result<()> {
        self.check_rows(rows)?;
        let mult = self.binding.params.mult as usize;
        let hidden = self.binding.params.hidden as usize;
        for copy in 0..mult {
            copy::columns(
                s,
                embedded,
                &mut self.stream.slice_mut(..rows * mult * hidden),
                copy::Rect {
                    rows,
                    width: hidden,
                    src_pitch: hidden,
                    src_col: 0,
                    dst_pitch: mult * hidden,
                    dst_col: copy * hidden,
                },
            )?;
        }
        if let Some(carry) = &mut self.carry {
            let count = rows * mult;
            let one_hot = self
                .one_hot
                .as_ref()
                .context("mHC carry is bound without its one-hot pre-mix buffer")?;
            s.memcpy_dtod(&one_hot.slice(..count), &mut carry.slice_mut(..count))?;
        }
        Ok(())
    }

    /// Stream initialization of one forward: `mult` copies of each embedded
    /// token row and the one-hot carried pre-mix on copy 0. Device-only: no
    /// D2H, no host staging, graph-capturable.
    pub fn begin_forward(
        &mut self,
        s: &Arc<CudaStream>,
        rows: usize,
        ids: &CudaSlice<u32>,
        embed: &CudaSlice<bf16>,
    ) -> Result<()> {
        self.check_rows(rows)?;
        ensure!(
            ids.len() >= rows,
            "mHC gather has {} ids for {rows} rows",
            ids.len()
        );
        let mult = self.binding.params.mult as usize;
        let hidden = self.binding.params.hidden as usize;
        let ids_rows = ids.slice(..rows);
        unsafe {
            s.launch_builder(&self.embed_streams)
                .arg(embed)
                .arg(&ids_rows)
                .arg(&mut self.stream.slice_mut(..rows * mult * hidden))
                .arg(&(rows as i32))
                .arg(&(mult as i32))
                .arg(&(hidden as i32))
                .launch(flat(rows * mult * hidden))?;
        }
        if let Some(carry) = &mut self.carry {
            let count = rows * mult;
            let one_hot = self
                .one_hot
                .as_ref()
                .context("mHC carry is bound without its one-hot pre-mix buffer")?;
            s.memcpy_dtod(&one_hot.slice(..count), &mut carry.slice_mut(..count))?;
        }
        Ok(())
    }

    /// Reallocates the per-row state for a larger workspace; the stream and
    /// carry are re-initialized at every forward. The bound weights are
    /// retained.
    pub fn grow(&mut self, s: &Arc<CudaStream>, rows: usize) -> Result<()> {
        ensure!(rows >= self.rows, "mHC runtime rows cannot shrink");
        if rows == self.rows {
            return Ok(());
        }
        let (mult, hidden) = (
            self.binding.params.mult as usize,
            self.binding.params.hidden as usize,
        );
        let carries = self.binding.policy.attention == HcPreSource::Carried;
        self.stream = s.alloc_zeros(rows * mult * hidden)?;
        self.stream_next = s.alloc_zeros(rows * mult * hidden)?;
        if carries {
            self.carry = Some(s.alloc_zeros(rows * mult)?);
            self.one_hot = Some(alloc_one_hot(s, rows, mult)?);
        }
        if self.binding.policy.ffn == HcPreSource::AttentionOwn {
            self.attn_pre = Some(s.alloc_zeros(rows * mult)?);
        }
        self.mix_pre = s.alloc_zeros(rows * mult)?;
        self.head_pre = s.clone_htod(&vec![1.0 / mult as f32; rows * mult])?;
        self.mix_post = s.alloc_zeros(rows * mult)?;
        self.mix_comb = s.alloc_zeros(rows * mult * mult)?;
        if self.mix_partials.is_some() {
            self.mix_partials = Some(s.alloc_zeros(rows * (mult * (mult + 2) + 1))?);
        }
        self.rows = rows;
        Ok(())
    }
}
